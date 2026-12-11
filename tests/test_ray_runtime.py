"""Local Ray startup must not select a TUN address or join another cluster."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backfed.utils.system_utils import ray_init


class RayRuntimeTests(unittest.TestCase):
    def setUp(self):
        initialized = patch("backfed.utils.system_utils.ray.is_initialized", return_value=False)
        self.initialized = initialized.start()
        self.addCleanup(initialized.stop)
        init = patch("backfed.utils.system_utils.ray.init")
        self.init = init.start()
        self.addCleanup(init.stop)
        self.init.return_value = SimpleNamespace(address_info={"node_ip_address": "127.0.0.1"})

    def test_startup_is_explicitly_local_and_keeps_requested_resources(self):
        # RAY_ADDRESS is deliberately stale, as can happen after a previous run.
        with patch.dict(os.environ, {"RAY_ADDRESS": "198.18.0.0:6379"}):
            ray_init(num_gpus=2, num_cpus=6, namespace="CIFAR10_unweighted_fedavg")
        self.init.assert_called_once()
        kwargs = self.init.call_args.kwargs
        self.assertEqual(kwargs["address"], "local")
        self.assertEqual(kwargs["_node_ip_address"], "127.0.0.1")
        self.assertEqual(kwargs["num_gpus"], 2)
        self.assertEqual(kwargs["num_cpus"], 6)
        self.assertEqual(kwargs["namespace"], "CIFAR10_unweighted_fedavg")
        self.assertTrue(kwargs["log_to_driver"])
        self.assertTrue(kwargs["ignore_reinit_error"])

    def test_cpu_only_local_runtime_keeps_zero_gpu_resources(self):
        ray_init(num_gpus=0, num_cpus=2, namespace="cpu_smoke")
        self.init.assert_called_once()
        self.assertEqual(self.init.call_args.kwargs["num_gpus"], 0)
        self.assertEqual(self.init.call_args.kwargs["num_cpus"], 2)
        self.assertEqual(self.init.call_args.kwargs["address"], "local")

    def test_an_initialized_runtime_is_reused_without_reinitializing(self):
        self.initialized.return_value = True
        ray_init(num_gpus=2, num_cpus=6, namespace="already_running")
        self.init.assert_not_called()

    def test_value_error_propagates_without_auto_connect_retry(self):
        failure = ValueError("Invalid Ray configuration")
        self.init.side_effect = failure
        with self.assertRaises(ValueError) as caught:
            ray_init(num_gpus=1, num_cpus=4, namespace="bad_configuration")
        self.assertIs(caught.exception, failure)
        self.init.assert_called_once()
        self.assertEqual(self.init.call_args.kwargs["address"], "local")

    def test_runtime_error_propagates_without_auto_connect_retry(self):
        failure = RuntimeError("Ray initialization failed")
        self.init.side_effect = failure
        with self.assertRaises(RuntimeError) as caught:
            ray_init(num_gpus=0, num_cpus=2, namespace="failed_startup")
        self.assertIs(caught.exception, failure)
        self.init.assert_called_once()


if __name__ == "__main__":
    unittest.main()
