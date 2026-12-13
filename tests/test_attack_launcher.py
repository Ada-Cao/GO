"""The two-argument entry point must select the right preset and preserve logs."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments/run_attack.sh"


class AttackLauncherTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="backfed-launcher-")
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.capture = self.directory / "captured.json"
        self.python = self.directory / "fake python"
        self.python.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "Path(os.environ['LAUNCH_CAPTURE']).write_text(json.dumps({\n"
            "    'args': sys.argv[1:], 'cwd': os.getcwd(),\n"
            "    'unbuffered': os.environ.get('PYTHONUNBUFFERED')}))\n"
            "print('training stdout', flush=True)\n"
            "print('training stderr', file=sys.stderr, flush=True)\n"
            "raise SystemExit(int(os.environ.get('FAKE_EXIT_STATUS', '0')))\n"
        )
        self.python.chmod(0o755)
        self.env = {**os.environ, "PYTHON_BIN": str(self.python),
                    "LAUNCH_CAPTURE": str(self.capture), "DRY_RUN": "0"}

    def run_script(self, *args, env=None):
        return subprocess.run(["bash", str(SCRIPT), *map(str, args)], cwd=self.directory,
                              env=env or self.env, capture_output=True, text=True, timeout=15)

    def test_both_methods_use_the_same_profile_and_capture_stdout_and_stderr(self):
        for method in ["a3fl", "neurotoxin"]:
            with self.subTest(method=method):
                data, model = ("a3fl", "base") if method == "a3fl" else ("pattern", "neurotoxin")
                relative_log = Path("output dir") / f"{method} run.log"
                result = self.run_script(method, relative_log)
                self.assertEqual(result.returncode, 0, result.stderr)
                captured = json.loads(self.capture.read_text())
                self.assertEqual(captured["args"], ["-u", "main.py", "--config-name",
                    "cifar10", f"atk_config.data_poison_method={data}",
                    f"atk_config.model_poison_method={model}", f"dir_tag={method}_attack"])
                self.assertEqual(Path(captured["cwd"]), ROOT)
                self.assertEqual(captured["unbuffered"], "1")
                text = (self.directory / relative_log).read_text()
                for marker in ["training stdout", "training stderr", "exit_status=0"]:
                    self.assertIn(marker, text)
                self.assertIn("training stdout", result.stdout)
                self.assertIn("training stderr", result.stdout)

    def test_training_failure_exit_code_is_not_hidden_by_tee(self):
        logfile = self.directory / "failure.log"
        result = self.run_script("neurotoxin", logfile,
                                 env={**self.env, "FAKE_EXIT_STATUS": "7"})
        self.assertEqual(result.returncode, 7)
        self.assertIn("exit_status=7", logfile.read_text())
        self.assertIn("FAILED", result.stderr)

    def test_existing_log_is_preserved_and_training_does_not_start(self):
        logfile = self.directory / "existing.log"
        logfile.write_text("previous experimental evidence\n")
        result = self.run_script("a3fl", logfile)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(logfile.read_text(), "previous experimental evidence\n")
        self.assertFalse(self.capture.exists())

    def test_invalid_arguments_fail_before_creating_a_log(self):
        for args in [(), ("a3fl",), ("dba", "new.log"), ("a3fl", ""),
                     ("a3fl", "new.log", "num_rounds=5")]:
            with self.subTest(args=args):
                result = self.run_script(*args)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertFalse(self.capture.exists())
                self.assertFalse((self.directory / "new.log").exists())
        self.assertEqual(self.run_script("--help").returncode, 0)

    def test_dry_run_does_not_create_logs_or_start_training(self):
        result = self.run_script("neurotoxin", "not-created/run.log",
                                 env={**self.env, "DRY_RUN": "1"})
        self.assertEqual(result.returncode, 0)
        self.assertIn("--config-name cifar10", result.stdout)
        self.assertIn("atk_config.model_poison_method=neurotoxin", result.stdout)
        self.assertFalse(self.capture.exists())
        self.assertFalse((self.directory / "not-created").exists())

    def test_old_sweep_environment_does_not_override_the_fixed_profile(self):
        result = self.run_script("neurotoxin", "fixed.log", env={**self.env,
            "METHODS": "dba", "SEEDS": "123456", "NUM_ROUNDS": "3",
            "CHECKPOINT": "incorrect-model.pth", "FRACTIONS": "0.9"})
        self.assertEqual(result.returncode, 0, result.stderr)
        args = json.loads(self.capture.read_text())["args"]
        self.assertEqual(args[-1], "dir_tag=neurotoxin_attack")
        self.assertIn("atk_config.model_poison_method=neurotoxin", args)
        self.assertEqual(len(args), 7)

    def test_native_config_keeps_all_modules_and_the_shared_protocol(self):
        with initialize_config_dir(version_base=None, config_dir=str(ROOT / "config")):
            native = compose(config_name="cifar10")
            for method, data, model in [("a3fl", "a3fl", "base"),
                                        ("neurotoxin", "pattern", "neurotoxin")]:
                with self.subTest(method=method):
                    cfg = compose(config_name="cifar10", overrides=[
                        f"atk_config.data_poison_method={data}",
                        f"atk_config.model_poison_method={model}", f"dir_tag={method}_attack"])
                    self.assertEqual(cfg.atk_config.data_poison_method, data)
                    self.assertEqual(cfg.atk_config.model_poison_method, model)
                    self.assertEqual(cfg.checkpoint,
                        native.checkpoint)
                    self.assertEqual(cfg.checkpoint_validation, native.checkpoint_validation)
                    self.assertEqual(cfg.expected_checkpoint_round, 2000)
                    self.assertEqual(cfg.num_rounds, 1100)
                    self.assertEqual((cfg.atk_config.poison_start_round, cfg.atk_config.poison_end_round),
                                     (2001, 2100))
                    self.assertEqual(cfg.client_schedule.num_rounds, 1100)
                    self.assertEqual(cfg.atk_config.num_adversaries_per_round, 1)
                    self.assertEqual(cfg.client_config.lr, .002)
                    self.assertEqual(cfg.atk_config.poison_lr, .002)
                    self.assertEqual(cfg.atk_config.poison_epochs, 2)
                    self.assertEqual(cfg.aggregator_config.unweighted_fedavg.eta, 1)
                    self.assertIsNone(cfg.client_config.min_train_batch_size)
                    self.assertFalse(cfg.client_config.reseed_each_round)
                    self.assertEqual(cfg.num_workers, 0)
                    self.assertEqual(cfg.save_logging, "csv")
                    self.assertFalse(cfg.progress_bar)
                    self.assertEqual(cfg.dir_tag, f"{method}_attack")
                    self.assertIsInstance(cfg.cuda_visible_devices, str)
                    for key in ["data_poison_config", "model_poison_config", "atk_optimizer_config"]:
                        self.assertEqual(OmegaConf.to_container(cfg.atk_config[key]),
                                         OmegaConf.to_container(native.atk_config[key]))
                    self.assertEqual(OmegaConf.to_container(cfg.aggregator_config),
                                     OmegaConf.to_container(native.aggregator_config))
                    self.assertTrue({"pattern", "a3fl", "distributed", "cerberus", "iba"}
                                    <= set(cfg.atk_config.data_poison_config))
                    self.assertTrue({"base", "neurotoxin", "chameleon", "anticipate"}
                                    <= set(cfg.atk_config.model_poison_config))


if __name__ == "__main__":
    unittest.main()
