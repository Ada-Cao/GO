"""Round snapshots must retain the actual evaluated model and its trigger."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import open_dict

from backfed.servers.base_server import BaseServer


ROOT = Path(__file__).resolve().parents[1]


class RoundSnapshotTests(unittest.TestCase):
    def setUp(self):
        cuda = patch("torch.cuda.is_available", return_value=False)
        cuda.start()
        self.addCleanup(cuda.stop)

    def server(self, output_dir, start=2099, rounds=4, method="a3fl"):
        with initialize_config_dir(version_base=None, config_dir=str(ROOT / "config")):
            cfg = compose(config_name="cifar10")
        cfg.num_rounds = rounds
        cfg.training_mode = "sequential"
        cfg.progress_bar = False
        cfg.save_logging = None
        cfg.save_checkpoint_rounds = []
        cfg.atk_config.data_poison_method = method
        cfg.atk_config.malicious_clients = [0]
        with open_dict(cfg):
            cfg.output_dir = str(output_dir)
        server = object.__new__(BaseServer)
        server.config = cfg
        server.start_round = start
        server.current_round = start
        server.global_model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.BatchNorm1d(2))
        server.fl_dataloader = SimpleNamespace(partition_digest="test-partition")
        server.client_manager = SimpleNamespace(get_poison_rounds=lambda: [2100])
        options = {"save_trigger_at_last": False} if method == "a3fl" else {}
        server.poison_module = instantiate(cfg.atk_config.data_poison_config[method],
                                           params=cfg.atk_config, _recursive_=False, **options)

        def one_round(round_number):
            with torch.no_grad():
                for value in server.global_model.state_dict().values():
                    value.fill_(round_number)
                if hasattr(server.poison_module, "trigger_image"):
                    server.poison_module.trigger_image.fill_(round_number / 10000)
            return {"test_clean_acc": .99 if round_number == start else .91,
                    "test_backdoor_acc": .8, "test_clean_samples": 10000}, {}, None

        server.run_one_round = one_round
        return server

    def run_server(self, server):
        with patch("backfed.servers.base_server.log"), patch("backfed.servers.base_server.log_metrics"):
            server.run_experiment()

    def test_attack_end_and_final_snapshots_use_current_model_not_best_acc(self):
        with tempfile.TemporaryDirectory() as directory:
            server = self.server(directory)
            self.run_server(server)
            files = sorted((Path(directory) / "checkpoints").glob("*.pth"))
            self.assertEqual([path.name for path in files],
                             ["resnet18_round_2100_dir_0.9.pth", "resnet18_round_2102_dir_0.9.pth"])
            for path, expected_round in zip(files, [2100, 2102]):
                saved = torch.load(path, map_location="cpu", weights_only=True)
                self.assertEqual(saved["server_round"], expected_round)
                self.assertEqual(saved["metrics"]["test_clean_acc"], .91)
                for value in saved["model_state"].values():
                    self.assertTrue(torch.all(value == expected_round))
                    self.assertEqual(value.device.type, "cpu")
                self.assertTrue(torch.allclose(saved["poison_state"]["trigger_image"],
                                              torch.full((3, 32, 32), expected_round / 10000)))
                self.assertEqual(saved["partition_digest"], "test-partition")
                self.assertEqual(saved["config"]["client_config"]["lr"], .002)
            self.assertTrue(torch.all(server.best_model_state["0.weight"] == 2099))
            self.assertFalse(list(Path(directory).rglob("*.tmp")))

    def test_shortened_run_still_saves_its_actual_final_round(self):
        with tempfile.TemporaryDirectory() as directory:
            server = self.server(directory, start=2001, rounds=2)
            self.run_server(server)
            files = list((Path(directory) / "checkpoints").glob("*.pth"))
            self.assertEqual([path.name for path in files], ["resnet18_round_2002_dir_0.9.pth"])

    def test_final_round_matching_attack_end_is_saved_once(self):
        with tempfile.TemporaryDirectory() as directory:
            server = self.server(directory, start=2001, rounds=2)
            server.config.atk_config.poison_end_round = 2002
            with patch.object(server, "_save_round_snapshot", wraps=server._save_round_snapshot) as save:
                self.run_server(server)
            self.assertEqual(save.call_count, 1)
            self.assertEqual(list(server.config.snapshot_rounds), [2002])

    def test_snapshot_flag_can_disable_all_new_saves(self):
        with tempfile.TemporaryDirectory() as directory:
            server = self.server(directory)
            server.config.save_round_snapshots = False
            self.run_server(server)
            self.assertFalse(list(Path(directory).rglob("*.pth")))

    def test_dba_state_and_models_are_isolated_between_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            for run in ["first", "second"]:
                server = self.server(Path(directory) / run, method="distributed")
                server.poison_module.poison_update(0, 2100, selected_malicious_clients=[0])
                self.run_server(server)
                path = Path(server.config.output_dir) / "checkpoints/resnet18_round_2100_dir_0.9.pth"
                saved = torch.load(path, map_location="cpu", weights_only=True)
                state = saved["poison_state"]
                self.assertEqual(state["shared_resources"]["participation_count"], 1)
                self.assertEqual(state["shared_resources"]["round_assignments"], {0: 0})
                self.assertEqual(state["server_mask"][0].sum().item(), 25)
                self.assertEqual(state["trigger_color"].tolist(), [1., 0., 0.])
            self.assertEqual(len(list(Path(directory).rglob("*.pth"))), 4)

    def test_snapshot_copy_is_independent_and_does_not_consume_rng(self):
        tensor = torch.ones(2)
        rng_before = torch.random.get_rng_state().clone()
        saved = BaseServer._snapshot_to_cpu({"a": [tensor], "b": (tensor,)})
        tensor.zero_()
        self.assertTrue(torch.equal(saved["a"][0], torch.ones(2)))
        self.assertTrue(torch.equal(saved["b"][0], torch.ones(2)))
        self.assertTrue(torch.equal(rng_before, torch.random.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
