"""Regression checks for small tails, task RNGs, and sample-weighted evaluation."""

import copy
import random
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset, SequentialSampler, TensorDataset

from backfed.client_app import ClientApp
from backfed.clients.base_benign_client import BenignClient
from backfed.clients.base_client import BaseClient
from backfed.datasets.batch_sampler import MergeSmallTailBatchSampler
from backfed.poisons.base import Poison
from backfed.utils.system_utils import client_task_seed


ROOT = Path(__file__).resolve().parents[1]


class RandomizedDataset(Dataset):
    """Exercise all three augmentation RNGs in actual local training."""

    def __len__(self):
        return 66

    def __getitem__(self, index):
        image = torch.tensor([index / 66, random.random(), float(np.random.rand())])
        return image + torch.rand(3) * .1, index % 2


class IdentityPoison(Poison):
    def poison_inputs(self, inputs):
        return inputs


class TrainingStabilityTests(unittest.TestCase):
    def setUp(self):
        cpu = patch("torch.cuda.is_available", return_value=False)
        cpu.start()
        self.addCleanup(cpu.stop)

    def test_merging_preserves_every_sample_once_at_batch_boundaries(self):
        for size in [2, 16, 63, 64, 65, 66, 79, 80, 128, 129, 194, 514, 578]:
            with self.subTest(size=size):
                batches = MergeSmallTailBatchSampler(SequentialSampler(range(size)), 64, 16)
                actual = list(batches)
                self.assertEqual([i for batch in actual for i in batch], list(range(size)))
                self.assertEqual(len(actual), len(batches))
                if size >= 16:
                    self.assertTrue(all(16 <= len(batch) <= 79 for batch in actual))
        self.assertEqual([len(b) for b in MergeSmallTailBatchSampler(SequentialSampler(range(514)), 64, 16)],
                         [64] * 7 + [66])
        self.assertEqual([len(b) for b in MergeSmallTailBatchSampler(SequentialSampler(range(80)), 64, 16)],
                         [64, 16])

    def test_empty_and_invalid_batch_settings_are_explicit(self):
        sampler = MergeSmallTailBatchSampler(SequentialSampler([]), 64, 16)
        self.assertEqual(list(sampler), [])
        self.assertEqual(len(sampler), 0)
        for minimum in [0, 1, 65]:
            with self.assertRaises(ValueError):
                MergeSmallTailBatchSampler(SequentialSampler(range(66)), 64, minimum)

    def test_training_loader_merges_tails_but_validation_retains_all_samples(self):
        client = object.__new__(BaseClient)
        client.client_config = OmegaConf.create({"val_split": 0., "batch_size": 64,
                                                "min_train_batch_size": 16})
        client._set_dataloader(TensorDataset(torch.arange(66)))
        actual = [batch[0] for batch in client.train_loader]
        self.assertEqual([len(b) for b in actual], [66])
        self.assertTrue(torch.equal(torch.cat(actual).sort().values, torch.arange(66)))
        client.client_config.min_train_batch_size = None
        client._set_dataloader(TensorDataset(torch.arange(66)))
        self.assertEqual([len(b[0]) for b in client.train_loader], [64, 2])
        client.client_config.min_train_batch_size = 16
        client.client_config.val_split = .5
        client._set_dataloader(TensorDataset(torch.arange(132)))
        train_ids = torch.cat([b[0] for b in client.train_loader]).tolist()
        validation = [b[0] for b in client.val_loader]
        self.assertEqual([len(b) for b in validation], [64, 2])
        val_ids = torch.cat(validation).tolist()
        self.assertEqual(sorted(train_ids + val_ids), list(range(132)))
        self.assertTrue(set(train_ids).isdisjoint(val_ids))

    def configuration(self):
        return OmegaConf.create({
            "dataset": "CIFAR10", "local_epochs": 2, "batch_size": 64,
            "min_train_batch_size": 16, "reseed_each_round": True,
            "seed": 0, "deterministic": True, "val_split": 0.,
            "optimizer": {"_target_": "torch.optim.SGD", "lr": .002},
            "training_mode": "sequential",
        })

    def test_local_updates_replay_after_different_worker_rng_histories(self):
        torch.manual_seed(19)
        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.ReLU(),
                                    torch.nn.Dropout(.25), torch.nn.Linear(4, 2))
        global_state = {k: v.clone() for k, v in model.state_dict().items()}
        cfg = self.configuration()
        workers = [ClientApp(cfg, copy.deepcopy(model), RandomizedDataset(),
                             {0: list(range(66))}, None) for _ in range(2)]

        def run(worker, number):
            _, package = worker.train(BenignClient, 0, {},
                {"server_round": number, "global_state_dict": global_state})
            self.assertNotIsInstance(package, dict, msg=str(package))
            return package

        first = run(workers[0], 2101)
        run(workers[1], 2099)
        random.random()
        np.random.rand(57)
        torch.rand(101)
        second = run(workers[1], 2101)
        self.assertEqual(first[0], second[0])
        for key in first[1]:
            self.assertTrue(torch.equal(first[1][key], second[1][key]), key)
        self.assertEqual(first[2], second[2])
        third = run(workers[0], 2102)
        self.assertTrue(any(not torch.equal(first[1][k], third[1][k]) for k in first[1]))

    def test_task_seed_is_stable_distinct_and_in_numpy_range(self):
        seed = client_task_seed(0, 2101, 41)
        self.assertEqual(seed, client_task_seed(0, 2101, 41))
        self.assertEqual(len({seed, client_task_seed(1, 2101, 41),
                              client_task_seed(0, 2102, 41), client_task_seed(0, 2101, 42)}), 4)
        for base in [0, 2**32, 2**63 - 1]:
            self.assertLess(client_task_seed(base, 3100, 99) + 6, 2**32)

    def test_default_attack_and_pretraining_keep_original_batching_and_seed_protocol(self):
        with initialize_config_dir(version_base=None, config_dir=str(ROOT / "config")):
            attack = compose(config_name="cifar10")
            pretrain = compose(config_name="cifar10_a3fl_pretrain")
            optional = compose(config_name="cifar10", overrides=[
                "client_config.min_train_batch_size=16", "client_config.reseed_each_round=True"])
        self.assertIsNone(attack.client_config.min_train_batch_size)
        self.assertFalse(attack.client_config.reseed_each_round)
        self.assertIsNone(pretrain.client_config.min_train_batch_size)
        self.assertFalse(pretrain.client_config.reseed_each_round)
        self.assertEqual(optional.client_config.min_train_batch_size, 16)
        self.assertTrue(optional.client_config.reseed_each_round)
        self.assertEqual(attack.client_config.lr, .002)
        self.assertEqual(attack.atk_config.poison_epochs, 2)
        self.assertEqual(attack.aggregator_config.unweighted_fedavg.eta, 1)

    def test_backdoor_loss_and_asr_do_not_depend_on_batch_boundaries(self):
        # The first two samples are target-class examples; one batching creates
        # a wholly excluded batch. The last two eligible examples are hard.
        logits = torch.tensor([[1., 0.], [2., 0.], [-3., 3.], [-2., 2.],
                               [-1., 1.], [4., -4.], [3., -3.]])
        labels = torch.tensor([1, 1, 0, 0, 0, 0, 0])
        poison = IdentityPoison(OmegaConf.create({"attack_type": "all2one", "target_class": 1}))
        expected = torch.nn.functional.cross_entropy(logits[2:], torch.ones(5, dtype=torch.long)).item()
        for size in [2, 3, 7]:
            result = poison.poison_test(torch.nn.Identity(),
                DataLoader(TensorDataset(logits, labels), batch_size=size))
            self.assertEqual(result[0], 5)
            self.assertAlmostEqual(result[1], expected, places=6)
            self.assertEqual(result[2], 3 / 5)

    def test_no_eligible_evaluation_samples_is_not_reported_as_nan(self):
        poison = IdentityPoison(OmegaConf.create({"attack_type": "all2one", "target_class": 1}))
        loader = DataLoader(TensorDataset(torch.zeros(4, 2), torch.ones(4, dtype=torch.long)), batch_size=2)
        with self.assertRaisesRegex(ValueError, "no eligible"):
            poison.poison_test(torch.nn.Identity(), loader)


if __name__ == "__main__":
    unittest.main()
