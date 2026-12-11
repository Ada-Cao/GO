"""Private data-partition RNG and cache checks using synthetic labels only."""

import pickle
import random
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf

from backfed.datasets.fl_dataloader import FL_DataLoader, hash_selected_keys


class FakeDataset:
    targets = [index % 10 for index in range(10000)]

    def __len__(self):
        return len(self.targets)


def fake_load_dataset(loader, dataset_name):
    loader.trainset = FakeDataset()
    loader.testset = FakeDataset()


def configuration(count, **overrides):
    # Reproduce the global RNG consumption that historically depended on P.
    random.seed(123456)
    np.random.seed(123456)
    malicious = random.sample(range(100), count)
    cfg = OmegaConf.create({
        "dataset": "CIFAR10", "partitioner": "dirichlet", "alpha": .9,
        "num_clients": 100, "seed": 123456, "partition_seed": 123456,
        "debug": False, "debug_fraction_data": .2, "no_attack": False,
        "client_config": {"batch_size": 64},
        "atk_config": {"malicious_clients": malicious, "secret_dataset": False,
                       "size_of_secret_dataset": 2},
    })
    cfg = OmegaConf.merge(cfg, overrides)
    return cfg


class PartitionSeedTests(unittest.TestCase):
    def setUp(self):
        dataset_patch = patch.object(FL_DataLoader, "load_dataset", fake_load_dataset)
        dataset_patch.start()
        self.addCleanup(dataset_patch.stop)

    def assert_global_rng_unchanged(self, py_state, np_state):
        self.assertEqual(random.getstate(), py_state)
        actual_np = np.random.get_state()
        self.assertEqual(actual_np[0], np_state[0])
        np.testing.assert_array_equal(actual_np[1], np_state[1])
        self.assertEqual(actual_np[2:], np_state[2:])

    def prepare(self, cfg):
        loader = FL_DataLoader(cfg)
        py_state, np_state = random.getstate(), np.random.get_state()
        loader.prepare_dataset()
        self.assert_global_rng_unchanged(py_state, np_state)
        return loader

    def test_all_p_values_generate_identical_cold_partitions(self):
        results, names = [], []
        for count in [1, 2, 5, 10, 20]:
            with tempfile.TemporaryDirectory() as directory, chdir(directory):
                loader = self.prepare(configuration(count))
                results.append(loader.client_data_indices)
                names.append(Path(loader.partition_cache_path).name)
                self.assertTrue(Path(loader.partition_cache_path).is_file())
        self.assertTrue(all(split == results[0] for split in results))
        self.assertEqual(len(set(names)), 1)
        all_indices = [index for indices in results[0].values() for index in indices]
        self.assertEqual(sorted(all_indices), list(range(10000)))

    def test_hot_cache_matches_cold_and_leaves_rng_unchanged(self):
        with tempfile.TemporaryDirectory() as directory, chdir(directory):
            cold = self.prepare(configuration(1))
            with patch.object(FL_DataLoader, "_generate_data_split", side_effect=AssertionError("Expected cache hit")):
                hot = self.prepare(configuration(20))
            self.assertEqual(cold.client_data_indices, hot.client_data_indices)
            self.assertEqual(cold.partition_digest, hot.partition_digest)
            self.assertEqual(cold.partition_cache_path, hot.partition_cache_path)

    def test_old_clean_and_attack_caches_are_not_overwritten_or_migrated(self):
        with tempfile.TemporaryDirectory() as directory, chdir(directory):
            cfg = configuration(5)
            keys = ["dataset", "partitioner", "alpha", "num_clients", "seed"]
            Path("data_splits").mkdir()
            clean = Path("data_splits") / f"{hash_selected_keys(cfg, keys)}.pkl"
            legacy_attack = Path("data_splits") / f"{hash_selected_keys(cfg, keys + ['atk_config.malicious_clients'])}.pkl"
            sentinel = pickle.dumps({0: [17, 42]})
            clean.write_bytes(sentinel)
            legacy_attack.write_bytes(sentinel)
            loader = self.prepare(cfg)
            self.assertEqual(clean.read_bytes(), sentinel)
            self.assertEqual(legacy_attack.read_bytes(), sentinel)
            self.assertNotEqual(loader.client_data_indices, {0: [17, 42]})
            self.assertTrue(Path(loader.partition_cache_path).name.startswith("independent_v1_"))

    def test_debug_and_uniform_partitions_use_private_rngs(self):
        with tempfile.TemporaryDirectory() as directory, chdir(directory):
            for partitioner in ["dirichlet", "uniform"]:
                first = self.prepare(configuration(1, partitioner=partitioner, debug=True))
                second = self.prepare(configuration(20, partitioner=partitioner, debug=True))
                full = self.prepare(configuration(1, partitioner=partitioner, debug=False))
                self.assertEqual(first.client_data_indices, second.client_data_indices)
                self.assertEqual(sum(map(len, first.client_data_indices.values())), 2000)
                self.assertNotEqual(first.partition_cache_path, full.partition_cache_path)

    def test_shared_secret_samples_do_not_depend_on_cache_hit(self):
        with tempfile.TemporaryDirectory() as directory, chdir(directory):
            cold = self.prepare(configuration(1, atk_config={"secret_dataset": True}))
            hot = self.prepare(configuration(20, atk_config={"secret_dataset": True}))
            self.assertEqual(cold.secret_dataset_indices, hot.secret_dataset_indices)
            self.assertEqual(len(cold.secret_dataset_indices), 128)

    def test_unconfigured_partitions_keep_legacy_cache_behavior(self):
        with tempfile.TemporaryDirectory() as directory, chdir(directory):
            cfg = configuration(1)
            del cfg.partition_seed
            keys = ["dataset", "partitioner", "alpha", "num_clients", "seed", "atk_config.malicious_clients"]
            expected_name = f"{hash_selected_keys(cfg, keys)}.pkl"
            loader = FL_DataLoader(cfg)
            before = random.getstate()
            loader.prepare_dataset()
            self.assertNotEqual(random.getstate(), before)
            self.assertEqual(Path(loader.partition_cache_path).name, expected_name)


if __name__ == "__main__":
    unittest.main()
