"""Publish actual round 2000 and load identical weights for every attack."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict

from backfed.models.resnet_cifar import ResNet18
from backfed.servers.base_server import BaseServer


ROOT = Path(__file__).resolve().parents[1]
METHODS = [("base", "pattern"), ("base", "a3fl"), ("neurotoxin", "pattern"),
           ("base", "distributed"), ("cerberus", "cerberus"), ("neurotoxin", "a3fl")]


def configuration(name="cifar10", overrides=None):
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "config")):
        return compose(config_name=name, overrides=overrides or [])


class SharedBaselineTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("torch.cuda.is_available", return_value=False))
        directory = tempfile.TemporaryDirectory(prefix="backfed-baseline-")
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def training_server(self, start=1999, rounds=2):
        cfg = configuration("cifar10_a3fl_pretrain")
        cfg.baseline_checkpoint_path = str(self.directory / "common/round_2000.pth")
        cfg.num_rounds = rounds
        cfg.training_mode = "sequential"
        cfg.progress_bar = False
        cfg.save_logging = None
        with open_dict(cfg):
            cfg.output_dir = str(self.directory / "pretrain")
        server = object.__new__(BaseServer)
        server.config = cfg
        server.device = torch.device("cpu")
        server.start_round = start
        server.global_model = ResNet18()
        server.fl_dataloader = SimpleNamespace(partition_digest="partition-A")
        server.client_manager = SimpleNamespace(get_poison_rounds=lambda: [])
        server.poison_module = None

        def one_round(round_number):
            with torch.no_grad():
                server.global_model.conv1.weight.fill_(round_number / 10000)
            # Best ACC is deliberately before the exported final round.
            return {"test_clean_acc": .99 if round_number == start else .91}, {}, None

        server.run_one_round = one_round
        return server

    def publish(self):
        server = self.training_server()
        with patch("backfed.servers.base_server.log"), patch("backfed.servers.base_server.log_metrics"):
            server.run_experiment()
        return server, Path(server.config.pretrain_export_path)

    def attack_server(self, path, model="base", poison="pattern"):
        cfg = configuration(overrides=[f"atk_config.model_poison_method={model}",
                                       f"atk_config.data_poison_method={poison}"])
        cfg.baseline_checkpoint_path = str(path)
        cfg.checkpoint = str(path)
        cfg.checkpoint_validation = "clean_baseline"
        server = object.__new__(BaseServer)
        server.config = cfg
        server.device = torch.device("cpu")
        server.fl_dataloader = SimpleNamespace(partition_digest="partition-A")
        return server

    def test_final_checkpoint_uses_actual_round_not_best_acc_weights(self):
        server, path = self.publish()
        saved = torch.load(path, map_location="cpu", weights_only=True)
        self.assertEqual(saved["server_round"], 2000)
        self.assertEqual(saved["checkpoint_role"], "clean_attack_baseline")
        self.assertEqual(saved["metrics"]["test_clean_acc"], .91)
        self.assertTrue(saved["config"]["no_attack"])
        self.assertNotIn("poison_state", saved)
        self.assertTrue(torch.allclose(saved["model_state"]["conv1.weight"], torch.full_like(server.global_model.conv1.weight, .2)))
        self.assertFalse(torch.equal(saved["model_state"]["conv1.weight"], server.best_model_state["conv1.weight"]))
        snapshot = Path(server.config.output_dir) / "checkpoints/resnet18_round_2000_dir_0.9.pth"
        self.assertEqual(path.read_bytes(), snapshot.read_bytes())
        self.assertEqual(Path(str(path) + ".sha256").read_text().strip(), server._file_sha256(path))

    def test_all_six_attacks_start_at_2001_with_identical_weights_and_file_hash(self):
        training, path = self.publish()
        expected = training.global_model.state_dict()
        hashes = set()
        for model, poison in METHODS:
            with self.subTest(model=model, poison=poison):
                server = self.attack_server(path, model, poison)
                server._init_model()
                self.assertEqual(server.start_round, 2001)
                hashes.add(server.initial_checkpoint_sha256)
                self.assertTrue(all(torch.equal(value, server.global_model.state_dict()[key])
                                    for key, value in expected.items()))
        self.assertEqual(len(hashes), 1)

    def test_partition_changes_are_rejected_before_training(self):
        _, path = self.publish()
        server = self.attack_server(path)
        server.fl_dataloader.partition_digest = "different-partition"
        with self.assertRaisesRegex(ValueError, "partition digest"):
            server._load_checkpoint()
        server.config.checkpoint_validation = "legacy"
        with self.assertRaisesRegex(ValueError, "partition digest"):
            server._load_checkpoint()
        server.fl_dataloader.partition_digest = "partition-A"
        server.config.partition_seed = 1
        with self.assertRaisesRegex(ValueError, "partition_seed mismatch"):
            server._load_checkpoint()

    def test_short_smoke_run_does_not_publish_a_fake_round_2000_model(self):
        server = self.training_server(start=1, rounds=1)
        with patch("backfed.servers.base_server.log"), patch("backfed.servers.base_server.log_metrics"):
            server.run_experiment()
        self.assertFalse(Path(server.config.pretrain_export_path).exists())
        self.assertTrue((Path(server.config.output_dir) / "checkpoints/resnet18_round_1_dir_0.9.pth").is_file())

    def test_existing_shared_baseline_cannot_be_silently_replaced(self):
        server, path = self.publish()
        original = path.read_bytes()
        different = self.directory / "different.pth"
        torch.save({"different": torch.tensor(1)}, different)
        with self.assertRaises(FileExistsError):
            server._export_clean_baseline(different)
        self.assertEqual(path.read_bytes(), original)

    def test_legacy_attack_input_does_not_change_clean_pretraining_export(self):
        pretrain = configuration("cifar10_a3fl_pretrain")
        attack = configuration(overrides=["checkpoint=checkpoints/legacy.pth",
                                          "checkpoint_validation=legacy"])
        self.assertEqual(pretrain.seed, attack.seed)
        self.assertEqual(pretrain.partition_seed, attack.partition_seed)
        self.assertEqual(pretrain.pretrain_export_path, attack.baseline_checkpoint_path)
        self.assertNotEqual(pretrain.pretrain_export_path, attack.checkpoint)
        self.assertEqual(pretrain.checkpoint_validation, "clean_baseline")
        self.assertEqual(attack.checkpoint_validation, "legacy")
        self.assertEqual(pretrain.pretrain_export_round, attack.expected_checkpoint_round)

    def legacy_checkpoint(self, model_state=None):
        path = self.directory / "legacy.pth"
        torch.save({"server_round": 2000, "metrics": {}, "model_name": "resnet18",
                    "model_state": ResNet18().state_dict() if model_state is None else model_state}, path)
        server = self.attack_server(path)
        server.config.checkpoint_validation = "legacy"
        return server, path

    def test_legacy_checkpoint_loads_identical_weights_and_records_its_source(self):
        server, path = self.legacy_checkpoint()
        with open_dict(server.config):
            server.config.output_dir = str(self.directory / "comparison")
        before = path.read_bytes()
        expected = torch.load(path, map_location="cpu", weights_only=True)["model_state"]
        server._init_model()
        self.assertEqual(server.start_round, 2001)
        self.assertTrue(all(torch.equal(value, server.global_model.state_dict()[key])
                            for key, value in expected.items()))
        self.assertEqual(path.read_bytes(), before)
        reference = json.loads((Path(server.config.output_dir) / "initial_checkpoint_reference.json").read_text())
        self.assertEqual(reference["validation_mode"], "legacy")
        self.assertFalse(reference["clean_baseline_verified"])
        self.assertEqual(reference["sha256"], server._file_sha256(path))

    def test_strict_baseline_mode_rejects_missing_legacy_provenance(self):
        server, _ = self.legacy_checkpoint()
        server.config.checkpoint_validation = "clean_baseline"
        with self.assertRaisesRegex(ValueError, "actual-round clean"):
            server._load_checkpoint()

    def test_legacy_mode_still_rejects_incompatible_weights(self):
        server, _ = self.legacy_checkpoint({"wrong_layer": torch.zeros(1)})
        with self.assertRaisesRegex(RuntimeError, "state_dict"):
            server._init_model()


if __name__ == "__main__":
    unittest.main()
