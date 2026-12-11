"""Participant sampling must not depend on whether a data split is cached."""

import random
import re
import shlex
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

from hydra import compose, initialize_config_dir

from backfed.client_manager import ClientManager
from backfed.datasets.fl_dataloader import FL_DataLoader
from backfed.utils.system_utils import set_attack_config, set_random_seed


ROOT = Path(__file__).resolve().parents[1]


class FakeDataset:
    targets = [i % 10 for i in range(1000)]

    def __len__(self):
        return len(self.targets)


class Benign:
    pass


class Malicious:
    pass


def fake_load_dataset(loader, dataset_name):
    loader.trainset = FakeDataset()
    loader.testset = FakeDataset()


def sample_run(model_method="base", data_method="pattern"):
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "config")):
        cfg = compose(config_name="cifar10", overrides=[
            f"atk_config.model_poison_method={model_method}",
            f"atk_config.data_poison_method={data_method}",
        ])
    set_random_seed(cfg.seed, cfg.deterministic)
    set_attack_config(cfg)
    loader = FL_DataLoader(cfg)
    with patch.object(FL_DataLoader, "load_dataset", fake_load_dataset):
        loader.prepare_dataset()
    before = random.getstate()
    manager = ClientManager(cfg, Benign, Malicious, start_round=2001)
    unchanged_global_rng = before == random.getstate()
    participants = {
        number: sorted(client for clients in groups.values() for client in clients)
        for number, groups in manager.rounds_selection.items()
    }
    return list(cfg.atk_config.malicious_clients), dict(loader.client_data_indices), participants, unchanged_global_rng


class SamplingAndLegacyTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="backfed-schedules-")
        self.addCleanup(directory.cleanup)
        self.enterContext(chdir(directory.name))
        cuda = patch("torch.cuda.is_available", return_value=False)
        cuda.start()
        self.addCleanup(cuda.stop)

    def test_cold_and_warm_cache_have_identical_participation(self):
        with tempfile.TemporaryDirectory(prefix="backfed-sampling-") as directory, chdir(directory):
            self.assertFalse(Path("data_splits").exists())
            cold = sample_run()
            self.assertTrue(list(Path("data_splits").glob("*.pkl")))
            warm = sample_run()
            self.assertEqual(cold[:3], warm[:3])
            self.assertEqual(len(cold[2]), 1100)
            self.assertTrue(cold[3] and warm[3])

    def test_method_switches_keep_the_same_clients_and_participation(self):
        methods = [("base", "pattern"), ("base", "a3fl"),
                   ("neurotoxin", "pattern"), ("base", "distributed"),
                   ("cerberus", "cerberus"), ("neurotoxin", "a3fl")]
        with tempfile.TemporaryDirectory(prefix="backfed-methods-") as directory, chdir(directory):
            reference = sample_run(*methods[0])
            for model, data in methods[1:]:
                with self.subTest(model=model, data=data):
                    result = sample_run(model, data)
                    self.assertEqual(reference[:3], result[:3])
                    self.assertTrue(result[3])

    def test_attack_window_keeps_one_draw_and_classifies_every_selected_client(self):
        with initialize_config_dir(version_base=None, config_dir=str(ROOT / "config")):
            cfg = compose(config_name="cifar10", overrides=["atk_config.selection_scheme=random"])
        cfg.atk_config.malicious_clients = [95, 41, 31, 7, 21, 79, 13, 61, 4, 0]
        malicious = set(cfg.atk_config.malicious_clients)
        cfg.benign_clients = [client for client in range(cfg.num_clients) if client not in malicious]
        reference_rng = random.Random(cfg.client_selection_seed)
        expected = {number: reference_rng.sample(range(cfg.num_clients), cfg.num_clients_per_round)
                    for number in range(2001, 2101)}
        manager = ClientManager(cfg, Benign, Malicious, start_round=2001)
        for number, selected in expected.items():
            groups = manager.rounds_selection[number]
            actual = [client for clients in groups.values() for client in clients]
            self.assertEqual(set(actual), set(selected), f"Round {number} was sampled more than once")
            self.assertEqual(groups.get(Malicious, []), [client for client in selected if client in malicious])
            if not groups.get(Malicious):
                self.assertTrue(malicious.isdisjoint(actual))

    def test_normal_round_initialization_preserves_existing_schedule(self):
        with initialize_config_dir(version_base=None, config_dir=str(ROOT / "config")):
            cfg = compose(config_name="cifar10")
        set_random_seed(cfg.seed, cfg.deterministic)
        set_attack_config(cfg)
        manager = ClientManager(cfg, Benign, Malicious, start_round=2001)
        before = {number: {kind: list(clients) for kind, clients in groups.items()}
                  for number, groups in manager.rounds_selection.items()}
        rng_state = manager.rng.getstate()
        manager._initialize_normal_rounds()
        self.assertEqual(manager.rounds_selection, before)
        self.assertEqual(manager.rng.getstate(), rng_state)

    def test_participation_does_not_replay_the_adversary_pool_draw(self):
        with initialize_config_dir(version_base=None, config_dir=str(ROOT / "config")):
            cfg = compose(config_name="cifar10")
        cfg.num_rounds = 100
        cfg.atk_config.fraction_adversaries = .1
        first_round_is_entire_pool = []
        for seed in [0, 1, 17, 123456]:
            cfg.seed = seed
            set_random_seed(cfg.seed, cfg.deterministic)
            set_attack_config(cfg)
            manager = ClientManager(cfg, Benign, Malicious, start_round=2001)
            actual = {client for clients in manager.rounds_selection[2001].values() for client in clients}
            first_round_is_entire_pool.append(actual == set(cfg.atk_config.malicious_clients))
        # Replaying the pool-selection RNG makes this equality hold for EVERY
        # seed. A separate seed domain prevents that deterministic correlation.
        self.assertFalse(any(first_round_is_entire_pool))

    def test_attacker_counts_change_roles_but_not_participating_clients(self):
        with initialize_config_dir(version_base=None, config_dir=str(ROOT / "config")):
            cfg = compose(config_name="cifar10", overrides=["atk_config.selection_scheme=random"])
        schedules = []
        for fraction in [.01, .02, .05, .1, .2]:
            cfg.atk_config.fraction_adversaries = fraction
            set_random_seed(cfg.seed, cfg.deterministic)
            set_attack_config(cfg)
            manager = ClientManager(cfg, Benign, Malicious, start_round=2001)
            schedules.append({number: tuple(sorted(client for clients in groups.values() for client in clients))
                              for number, groups in manager.rounds_selection.items()})
        self.assertTrue(all(schedule == schedules[0] for schedule in schedules))

    def test_legacy_cifar_commands_keep_explicit_checkpoint_and_full_horizon(self):
        script = (ROOT / "experiments/fedavg_vs_attacks.sh").read_text()
        script = re.sub(r"\\\r?\n", "", script)
        commands = [shlex.split("python " + block, comments=True)
                    for block in re.split(r"(?m)^python ", script)[1:]]
        cifar = [tokens for tokens in commands if tokens[tokens.index("-cn") + 1] == "cifar10"]
        others = [tokens for tokens in commands if tokens[tokens.index("-cn") + 1] != "cifar10"]
        self.assertEqual(len(cifar), 4)
        checkpoint = "checkpoint=checkpoints/CIFAR10_unweighted_fedavg_0.5/resnet18_round_2000_dir_0.9.pth"
        for tokens in cifar:
            self.assertIn(checkpoint, tokens)
            self.assertIn("num_rounds=1100", tokens)
        for tokens in others:
            self.assertIn("checkpoint=2000", tokens)
            self.assertIn("num_rounds=600", tokens)


if __name__ == "__main__":
    unittest.main()
