"""Checks for loss parameters, checkpoint identity, and per-run artifacts."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict

from backfed.clients.base_client import BaseClient
from backfed.servers.base_server import BaseServer


ROOT = Path(__file__).resolve().parents[1]


class RuntimeAuditTests(unittest.TestCase):
    def configuration(self):
        with initialize_config_dir(version_base=None, config_dir=str(ROOT / "config")):
            cfg = compose(config_name="cifar10")
        cfg.atk_config.malicious_clients = [0]
        return cfg

    def server(self, cfg):
        server = object.__new__(BaseServer)
        server.config = cfg
        return server

    def checkpoint(self, path, marker=9, server_round=2000):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"server_round": server_round, "metrics": {},
                    "model_state": {"marker": torch.tensor(marker)}}, path)

    def test_local_model_loss_uses_reference_label_smoothing(self):
        cfg = self.configuration()
        self.assertTrue(cfg.deterministic)
        client = object.__new__(BaseClient)
        client.client_config = cfg.client_config
        client._set_criterion()
        logits, labels = torch.tensor([[2., -1., .5]]), torch.tensor([0])
        target = torch.tensor([[1 - .001 + .001 / 3, .001 / 3, .001 / 3]])
        expected = -(target * logits.log_softmax(dim=1)).sum()
        self.assertTrue(torch.allclose(client.criterion(logits, labels), expected))
        # Other profiles without this setting keep their original loss.
        client.client_config = OmegaConf.create({})
        client._set_criterion()
        self.assertEqual(client.criterion.label_smoothing, 0)

    def test_integer_checkpoint_loads_the_requested_alpha_only(self):
        cfg = self.configuration()
        cfg.checkpoint = 2000
        cfg.checkpoint_validation = "legacy" # This fixture deliberately uses the bundled format.
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / "checkpoints/CIFAR10_unweighted_fedavg_1.0"
            self.checkpoint(folder / "resnet18_round_2000_dir_0.1.pth", marker=1)
            self.checkpoint(folder / "resnet18_round_2000_dir_0.9.pth", marker=9)
            with patch("backfed.servers.base_server.os.getcwd", return_value=directory):
                result = self.server(cfg)._load_checkpoint()
            self.assertEqual(result["model_state"]["marker"].item(), 9)

    def test_checkpoint_cannot_silently_change_partition_or_resume_round(self):
        cfg = self.configuration()
        cfg.checkpoint = 2000
        cfg.checkpoint_validation = "legacy"
        with tempfile.TemporaryDirectory() as directory:
            wrong_alpha = Path(directory) / "checkpoints/CIFAR10_unweighted_fedavg_1.0/resnet18_round_2000_dir_0.1.pth"
            self.checkpoint(wrong_alpha)
            with patch("backfed.servers.base_server.os.getcwd", return_value=directory):
                with self.assertRaises(FileNotFoundError):
                    self.server(cfg)._load_checkpoint()
            wrong_round = Path(directory) / "wrong_round.pth"
            self.checkpoint(wrong_round, server_round=1900)
            cfg.checkpoint = str(wrong_round)
            with self.assertRaisesRegex(ValueError, "round-2000"):
                self.server(cfg)._load_checkpoint()

    def test_each_run_saves_its_own_trigger_and_preserves_internal_loss(self):
        with tempfile.TemporaryDirectory() as directory, patch("torch.cuda.is_available", return_value=False):
            saved = []
            for method in ["a3fl", "cerberus"]:
                for run in ["run1", "run2"]:
                    cfg = self.configuration()
                    cfg.training_mode = "sequential"
                    cfg.atk_config.data_poison_method = method
                    with open_dict(cfg):
                        cfg.output_dir = str(Path(directory) / run)
                    server = self.server(cfg)
                    server._init_poison_module()
                    poison = server.poison_module
                    if method == "a3fl":
                        self.assertEqual(poison.adversarial_loss_fn.label_smoothing, 0)
                    poison.poison_finish()
                    output = Path(poison.trigger_path) / f"{poison.trigger_name}_latest.pt"
                    self.assertTrue(output.is_file())
                    self.assertTrue(output.is_relative_to(Path(cfg.output_dir)))
                    saved.append(output)
            self.assertEqual(len(set(saved)), 4)


if __name__ == "__main__":
    unittest.main()
