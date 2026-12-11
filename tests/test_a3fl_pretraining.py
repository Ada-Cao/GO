"""Clean pretraining must use its round LR and preserve actual-round snapshots."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict
from torch.utils.data import TensorDataset

from backfed.clients.base_benign_client import BenignClient
from backfed.utils.logging_utils import init_csv_logger
from backfed.utils.lr_utils import a3fl_clean_learning_rate


ROOT = Path(__file__).resolve().parents[1]


def configuration(name="cifar10_a3fl_pretrain", overrides=None):
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "config")):
        return compose(config_name=name, overrides=overrides or [])


class A3FLPretrainingTests(unittest.TestCase):
    def test_profile_starts_clean_and_saves_current_round_weights(self):
        cfg = configuration()
        self.assertTrue(cfg.no_attack)
        self.assertIsNone(cfg.checkpoint)
        self.assertIsNone(cfg.pretrain_model_path)
        self.assertIsNone(cfg.expected_checkpoint_round)
        self.assertEqual(cfg.num_rounds, 2000)
        self.assertEqual(cfg.seed, 0)
        self.assertEqual(cfg.partition_seed, cfg.seed)
        self.assertEqual(cfg.aggregator_config.unweighted_fedavg.eta, 1)
        self.assertFalse(cfg.save_checkpoint)
        self.assertTrue(cfg.save_round_snapshots)
        self.assertIn(2000, cfg.snapshot_rounds)
        self.assertEqual(configuration(overrides=["num_rounds=1"]).client_config.lr_schedule.total_rounds, 2000)

    def test_reference_curve_boundaries(self):
        for number, expected in [(1, .01), (1000, .02), (1500, .01), (1900, .002), (1901, .002), (2000, .002)]:
            with self.subTest(round=number):
                self.assertAlmostEqual(a3fl_clean_learning_rate(number, .01, .02, 2000), expected)

    def test_actual_optimizer_step_uses_the_round_lr(self):
        cfg = configuration()
        cfg.client_config.local_epochs = 1
        cfg.client_config.momentum = 0
        cfg.client_config.weight_decay = 0
        cfg.client_config.label_smoothing = 0
        cfg.client_config.optimizer = cfg.client_optimizer_config.sgd
        dataset = TensorDataset(torch.ones(2, 2), torch.tensor([0, 0]))
        with patch("torch.cuda.is_available", return_value=False):
            model = torch.nn.Linear(2, 2, bias=False)
            torch.nn.init.zeros_(model.weight)
            client = BenignClient(0, dataset, model, cfg.client_config)
            _, updates, metrics = client.train({
                "global_state_dict": {k: v.clone() for k, v in model.state_dict().items()},
                "server_round": 1000,
            })
        self.assertAlmostEqual(client.optimizer.param_groups[0]["lr"], .02)
        self.assertAlmostEqual(metrics["train_lr"], .02)
        self.assertTrue(torch.allclose(updates["weight"], torch.tensor([[.01, .01], [-.01, -.01]])))

    def test_round_lr_is_written_to_csv(self):
        cfg = configuration()
        with tempfile.TemporaryDirectory() as directory:
            with open_dict(cfg):
                cfg.output_dir = directory
            logger = init_csv_logger(cfg)
            logger.log({"train_lr": .02}, step=1000)
            logger.finish()
            text = next(Path(directory).glob("*.csv")).read_text()
            self.assertIn("train_lr", text)
            self.assertIn("0.02", text)

    def test_attack_profile_keeps_fixed_late_stage_learning_rate(self):
        cfg = configuration("cifar10")
        self.assertIsNone(cfg.client_config.get("lr_schedule"))
        self.assertEqual(cfg.client_config.lr, .002)
        self.assertEqual(cfg.atk_config.poison_lr, .002)


if __name__ == "__main__":
    unittest.main()
