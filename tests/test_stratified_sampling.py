"""The CIFAR attack protocol guarantees 100 poisoned rounds, then 1000 clean rounds."""

import unittest
import tempfile
from contextlib import chdir
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from hydra import compose, initialize_config_dir

from backfed.client_manager import ClientManager
from backfed.utils.system_utils import set_attack_config, set_random_seed


ROOT = Path(__file__).resolve().parents[1]


class Benign:
    pass


class Malicious:
    pass


def schedule(seed=123456, config_name="cifar10", selection_seed=1):
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "config")):
        overrides = [f"seed={seed}"]
        if config_name == "cifar10":
            overrides.append(f"client_selection_seed={selection_seed}")
        cfg = compose(config_name=config_name, overrides=overrides)
    with patch("torch.cuda.is_available", return_value=False):
        set_random_seed(cfg.seed, cfg.deterministic)
    if not cfg.no_attack:
        set_attack_config(cfg)
    manager = ClientManager(cfg, Benign, Malicious, start_round=1 if cfg.no_attack else 2001)
    return cfg, manager


class StratifiedSamplingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="backfed-stratified-")
        self.addCleanup(directory.cleanup)
        self.enterContext(chdir(directory.name))

    def test_all_100_attack_rounds_have_one_attacker_and_nine_honest_clients(self):
        for seed in [0, 123456]:
            with self.subTest(seed=seed):
                cfg, manager = schedule(seed)
                attacker_pool = set(manager.malicious_clients)
                honest_pool = set(manager.benign_clients)
                self.assertEqual((len(attacker_pool), len(honest_pool)), (10, 90))
                self.assertEqual(manager.poison_rounds, list(range(2001, 2101)))
                for number in range(2001, 2101):
                    groups = manager.rounds_selection[number]
                    self.assertEqual(len(groups[Malicious]), 1)
                    self.assertEqual(len(groups[Benign]), 9)
                    self.assertTrue(set(groups[Malicious]) <= attacker_pool)
                    self.assertTrue(set(groups[Benign]) <= honest_pool)
                    self.assertEqual(len(set(groups[Malicious] + groups[Benign])), 10)
                    self.assertEqual(manager.malicious_clients_per_round[number], groups[Malicious])

    def test_next_1000_rounds_train_normally_and_include_the_former_attacker_pool(self):
        _, manager = schedule()
        seen = Counter()
        for number in range(2101, 3101):
            groups = manager.rounds_selection[number]
            self.assertEqual(set(groups), {Benign})
            self.assertEqual(len(groups[Benign]), 10)
            self.assertEqual(len(set(groups[Benign])), 10)
            self.assertEqual(manager.malicious_clients_per_round[number], [])
            seen.update(groups[Benign])
        self.assertEqual(set(seen), set(range(100)))
        self.assertEqual(len(manager.rounds_selection), 1100)
        self.assertEqual(sum(map(len, manager.malicious_clients_per_round.values())), 100)

    def test_training_seed_is_independent_of_the_fixed_participation_seed(self):
        _, first = schedule(0)
        _, repeated = schedule(0)
        _, different = schedule(1)
        self.assertEqual(first.rounds_selection, repeated.rounds_selection)
        self.assertEqual(first.rounds_selection, different.rounds_selection)

    def test_changing_only_participation_seed_preserves_pool_and_changes_rounds(self):
        _, first = schedule(selection_seed=1)
        _, different = schedule(selection_seed=2)
        self.assertEqual(list(first.malicious_clients), list(different.malicious_clients))
        self.assertNotEqual(first.rounds_selection, different.rounds_selection)

    def test_clean_pretraining_still_samples_all_clients_without_poisoning(self):
        cfg, manager = schedule(0, "cifar10_a3fl_pretrain")
        self.assertEqual(len(manager.rounds_selection), 2000)
        self.assertEqual(manager.poison_rounds, [])
        self.assertEqual(cfg.num_clients_per_round, 10)
        seen = set()
        for groups in manager.rounds_selection.values():
            self.assertEqual(set(groups), {Benign})
            self.assertEqual(len(set(groups[Benign])), 10)
            seen.update(groups[Benign])
        self.assertEqual(seen, set(range(100)))


if __name__ == "__main__":
    unittest.main()
