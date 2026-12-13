"""Missing optional telemetry must not prevent training or resource queries."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from omegaconf import OmegaConf
from torch.utils.data import TensorDataset

from backfed.client_app import ClientApp
from backfed.clients.base_benign_client import BenignClient
from backfed.context_actor import ContextActor
from backfed.utils.resource_utils import process_memory_usage


class OptionalMemoryStatsTests(unittest.TestCase):
    def test_missing_psutil_returns_unavailable_instead_of_zero(self):
        with patch.dict(sys.modules, {"psutil": None}):
            self.assertEqual(process_memory_usage(), {"rss": None, "vms": None, "shared": None})

    def test_available_psutil_preserves_memory_units(self):
        process = Mock()
        process.memory_info.return_value = SimpleNamespace(rss=2**30, vms=2**31, shared=2**20)
        module = SimpleNamespace(Process=Mock(return_value=process), Error=RuntimeError)
        with patch.dict(sys.modules, {"psutil": module}):
            self.assertEqual(process_memory_usage(), {"rss": 1024., "vms": 2048., "shared": 1.})

    def test_unreadable_process_does_not_break_telemetry(self):
        module = SimpleNamespace(Process=Mock(side_effect=OSError("unavailable")), Error=RuntimeError)
        with patch.dict(sys.modules, {"psutil": module}):
            self.assertEqual(process_memory_usage(), {"rss": None, "vms": None, "shared": None})

    def test_actor_resource_queries_work_without_psutil(self):
        client = object.__new__(ClientApp)
        actor_class = ContextActor.__ray_metadata__.modified_class
        actor = SimpleNamespace(shared_resources={2100: {}})
        with patch.dict(sys.modules, {"psutil": None}), patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(client.get_memory_usage(),
                             {"rss": None, "vms": None, "shared": None, "cuda_memory": {}})
            self.assertEqual(actor_class.get_memory_usage(actor),
                             {"rss": None, "vms": None, "shared": None,
                              "num_resource_packages": 1, "cuda_memory": {}})

    def test_local_training_completes_without_psutil(self):
        model = torch.nn.Linear(2, 2)
        initial = {k: v.clone() for k, v in model.state_dict().items()}
        cfg = OmegaConf.create({"seed": 0, "deterministic": True, "dataset": "CIFAR10",
            "val_split": 0., "batch_size": 4, "local_epochs": 1,
            "optimizer": {"_target_": "torch.optim.SGD", "lr": .002},
            "training_mode": "sequential", "reseed_each_round": True})
        dataset = TensorDataset(torch.ones(4, 2), torch.tensor([0, 0, 1, 1]))
        with patch("torch.cuda.is_available", return_value=False):
            worker = ClientApp(cfg, model, dataset, {0: list(range(4))}, None)
            with patch.dict(sys.modules, {"psutil": None}), patch("backfed.client_app.log") as log:
                _, results = worker.train(BenignClient, 0, {},
                    {"server_round": 2101, "global_state_dict": initial})
        self.assertIsInstance(results, tuple, msg=str(results))
        self.assertEqual(results[0], 4)
        self.assertIn("train_clean_loss", results[2])
        self.assertIn("RAM: N/A", log.call_args.args[1])


if __name__ == "__main__":
    unittest.main()
