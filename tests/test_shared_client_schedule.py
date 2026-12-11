"""Replay the complete saved schedule across methods, short runs, and restarts."""

import csv
import hashlib
import json
import multiprocessing
import random
import tempfile
import unittest
from contextlib import chdir
from pathlib import Path
from unittest.mock import patch

from hydra import compose, initialize_config_dir

from backfed.client_manager import ClientManager
from backfed.utils.system_utils import set_attack_config


ROOT = Path(__file__).resolve().parents[1]


class Benign:
    pass


class Malicious:
    pass


class OtherMalicious:
    pass


def configuration(overrides=None):
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "config")):
        return compose(config_name="cifar10", overrides=overrides or [])


def manager(cfg, start=2001, malicious_class=Malicious):
    set_attack_config(cfg)
    return ClientManager(cfg, Benign, malicious_class, start_round=start)


def concurrent_writer(queue):
    try:
        result = manager(configuration())
        queue.put((result.schedule_path, result.schedule_digest))
    except Exception as error:
        queue.put(("ERROR", repr(error)))


class SharedClientScheduleTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="backfed-replay-")
        self.addCleanup(directory.cleanup)
        self.enterContext(chdir(directory.name))

    def test_json_and_csv_store_all_1100_rounds_and_exactly_100_attacks(self):
        result = manager(configuration())
        path = Path(result.schedule_path)
        data = json.loads(path.read_text())
        self.assertEqual(len(data["rounds"]), 1100)
        self.assertEqual(data["rounds"][0]["round"], 2001)
        self.assertEqual(data["rounds"][-1]["round"], 3100)
        self.assertEqual(sum(bool(row["malicious_clients"]) for row in data["rounds"]), 100)
        with path.with_suffix(".csv").open(newline="") as stream:
            exported = list(csv.DictReader(stream))
        self.assertEqual(len(exported), 1100)
        self.assertEqual(sum(row["phase"] == "attack" for row in exported), 100)
        self.assertEqual(data["settings"]["malicious_clients"], random.Random(0).sample(range(100), 10))

    def test_all_methods_read_the_same_existing_file_without_regenerating(self):
        first = manager(configuration())
        original = Path(first.schedule_path).read_bytes()
        methods = [("base", "a3fl"), ("neurotoxin", "pattern"),
                   ("neurotoxin", "a3fl"), ("base", "distributed"),
                   ("cerberus", "cerberus")]
        with patch("backfed.client_schedule._generate", side_effect=AssertionError("Must read saved JSON")):
            for model, poison in methods:
                cfg = configuration([f"atk_config.model_poison_method={model}",
                                     f"atk_config.data_poison_method={poison}"])
                result = manager(cfg, malicious_class=OtherMalicious)
                self.assertEqual(result.schedule_path, first.schedule_path)
                self.assertEqual(result.schedule_digest, first.schedule_digest)
                for number, groups in first.rounds_selection.items():
                    self.assertEqual(result.rounds_selection[number].get(OtherMalicious, []),
                                     groups.get(Malicious, []))
                    self.assertEqual(result.rounds_selection[number].get(Benign), groups.get(Benign))
        self.assertEqual(Path(first.schedule_path).read_bytes(), original)

    def test_short_run_and_resume_consume_slices_of_the_full_saved_schedule(self):
        full = manager(configuration())
        short = manager(configuration(["num_rounds=2"]))
        resumed = manager(configuration(["num_rounds=3"]), start=2501)
        self.assertEqual(short.schedule_path, full.schedule_path)
        self.assertEqual(list(short.rounds_selection), [2001, 2002])
        self.assertEqual(len(json.loads(Path(short.schedule_path).read_text())["rounds"]), 1100)
        for number in [2001, 2002]:
            self.assertEqual(short.rounds_selection[number], full.rounds_selection[number])
        for number in [2501, 2502, 2503]:
            self.assertEqual(resumed.rounds_selection[number], full.rounds_selection[number])

    def test_pool_selection_ignores_and_preserves_global_rng_state(self):
        cfg = configuration()
        random.seed(723)
        before = random.getstate()
        set_attack_config(cfg)
        self.assertEqual(random.getstate(), before)
        expected = list(cfg.atk_config.malicious_clients)
        random.seed(999)
        set_attack_config(cfg)
        self.assertEqual(list(cfg.atk_config.malicious_clients), expected)
        cfg.atk_config.adversary_seed = 1
        set_attack_config(cfg)
        self.assertNotEqual(list(cfg.atk_config.malicious_clients), expected)

    def test_explicit_file_rejects_changed_settings_or_a_missing_file(self):
        original = manager(configuration())
        cfg = configuration([f"client_schedule.path={original.schedule_path}",
                             "client_selection_seed=2"])
        with self.assertRaisesRegex(ValueError, "settings do not match"):
            manager(cfg)
        cfg.client_schedule.path = str(Path("missing.json").resolve())
        with self.assertRaises(FileNotFoundError):
            manager(cfg)

    def test_corrupt_file_is_rejected_without_overwriting_it(self):
        original = manager(configuration())
        path = Path(original.schedule_path)
        data = json.loads(path.read_text())
        data["rounds"][0]["malicious_clients"] = []
        path.write_text(json.dumps(data))
        corrupted = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            manager(configuration())
        self.assertEqual(path.read_bytes(), corrupted)
        # A matching checksum alone is insufficient: role validation still runs.
        body = {"settings": data["settings"], "rounds": data["rounds"]}
        data["sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True,
                                                   separators=(",", ":")).encode()).hexdigest()
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Invalid or duplicate clients"):
            manager(configuration())

    def test_run_must_stay_inside_the_saved_horizon(self):
        with self.assertRaisesRegex(ValueError, "outside.*horizon"):
            manager(configuration(["num_rounds=1101"]))

    def test_concurrent_processes_share_one_complete_manifest(self):
        context = multiprocessing.get_context("fork")
        queue = context.Queue()
        processes = [context.Process(target=concurrent_writer, args=(queue,)) for _ in range(3)]
        try:
            for process in processes:
                process.start()
            for process in processes:
                process.join(timeout=15)
                self.assertFalse(process.is_alive())
                self.assertEqual(process.exitcode, 0)
            outputs = [queue.get(timeout=3) for _ in processes]
            self.assertNotEqual(outputs[0][0], "ERROR")
            self.assertEqual(len(set(outputs)), 1)
            self.assertEqual(len(list(Path("client_schedules").glob("*.json"))), 1)
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join()
            queue.close()


if __name__ == "__main__":
    unittest.main()
