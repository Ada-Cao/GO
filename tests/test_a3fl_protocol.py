"""CPU regression checks for the CIFAR-10 protocol and attack composition."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from backfed.clients.neurotoxin_malicious_client import NeurotoxinClient
from backfed.poisons import Distributed
from experiments.summarize_a3fl import summarize_run


ROOT = Path(__file__).resolve().parents[1]


def configuration():
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "config")):
        cfg = compose(config_name="cifar10")
    cfg.atk_config.malicious_clients = [0]
    return cfg


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 2, 1)
        self.fc = nn.Linear(2, 10)
        with torch.no_grad():
            self.fc.bias[2] = 100 # Reach ASR=100% before adaptation; it must still run.

    def forward(self, inputs):
        return self.fc(self.conv(inputs).mean(dim=(2, 3)))


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        device_patch = patch("torch.cuda.is_available", return_value=False)
        device_patch.start()
        self.addCleanup(device_patch.stop)
        self.cfg = configuration()

    def test_shared_budget_and_resume_window(self):
        cfg = self.cfg
        self.assertEqual(cfg.client_config.lr, 0.002)
        self.assertEqual(cfg.client_config.lr, cfg.atk_config.poison_lr)
        self.assertEqual(cfg.atk_config.poison_epochs, 2)
        self.assertEqual(cfg.atk_config.poison_ratio, 0.25)
        self.assertFalse(cfg.atk_config.step_scheduler)
        self.assertEqual(cfg.atk_config.model_poison_config.neurotoxin.gradient_mask_ratio, 0.95)
        self.assertEqual(cfg.aggregator_config.unweighted_fedavg.eta, 1.0)
        self.assertEqual((cfg.atk_config.poison_start_round, cfg.atk_config.poison_end_round), (2001, 2100))
        self.assertEqual(2000 + cfg.num_rounds, 3100)
        self.assertIn("round_2000", cfg.checkpoint)
        self.assertEqual(cfg.atk_config.data_poison_config.a3fl.trigger_outter_epochs, 200)
        self.assertEqual(cfg.atk_config.data_poison_config.a3fl.dm_adv_K, 1)

    def test_fixed_patch_and_dynamic_patches_share_the_same_region(self):
        images = torch.full((1, 3, 32, 32), 0.25)
        for method in ["pattern", "a3fl", "cerberus"]:
            options = {} if method == "pattern" else {"save_trigger_at_last": False}
            poison = instantiate(self.cfg.atk_config.data_poison_config[method],
                                 params=self.cfg.atk_config, _recursive_=False, **options)
            mask = poison.trigger_image_weight.bool()
            self.assertEqual(mask.sum().item(), 3 * 25)
            self.assertTrue(mask[:, 2:7, 2:7].all())
            result = poison.poison_inputs(images)
            self.assertTrue(torch.equal(result[0][~mask], images[0][~mask]))
            if method == "pattern":
                self.assertTrue(torch.equal(result[0, :, 2, 2], torch.tensor([1., 0., 0.])))

    def test_square_dba_partition_rotation_and_synchronization(self):
        torch.manual_seed(42)
        state = torch.random.get_rng_state().clone()
        poison = instantiate(self.cfg.atk_config.data_poison_config.distributed,
                             params=self.cfg.atk_config, client_id=0, _recursive_=False)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        pieces = [set(piece) for piece in poison.trigger_patterns]
        self.assertEqual(len(pieces), 4)
        self.assertEqual(sum(map(len, pieces)), 25)
        self.assertEqual(set.union(*pieces), {(x, y) for x in range(2, 7) for y in range(2, 7)})
        masks = []
        for server_round in range(2001, 2005):
            poison.poison_update(client_id=0, server_round=server_round)
            masks.append(poison.client_masks[0].clone())
        self.assertTrue(torch.equal(sum(masks), poison.server_mask))
        peer = instantiate(self.cfg.atk_config.data_poison_config.distributed,
                           params=self.cfg.atk_config, client_id=0, _recursive_=False)
        peer.update_shared_resources(poison.get_shared_resources())
        self.assertTrue(torch.equal(poison.client_masks[0], peer.client_masks[0]))
        poison.set_client_id(-1)
        image = torch.full((1, 3, 32, 32), .25)
        result = poison.poison_inputs(image)
        self.assertTrue(torch.equal(result[0, :, 2, 2], torch.tensor([1., 0., 0.])))
        legacy = Distributed(self.cfg.atk_config)
        self.assertEqual(legacy.server_mask[0].sum().item(), 25)
        self.assertTrue((legacy.poison_inputs(image)[0, :, 1, 1] == 1).all())

    def test_adversarial_adaptation_runs_after_high_asr(self):
        poison = instantiate(self.cfg.atk_config.data_poison_config.a3fl,
                             params=self.cfg.atk_config, save_trigger_at_last=False,
                             trigger_outter_epochs=3, dm_adv_epochs=1, _recursive_=False)
        model = TinyNet()
        before = {key: value.clone() for key, value in model.state_dict().items()}
        loader = DataLoader(TensorDataset(torch.rand(4, 3, 32, 32), torch.tensor([0, 1, 3, 4])), batch_size=4)
        with patch.object(poison, "get_adv_model", wraps=poison.get_adv_model) as construct:
            poison.search_trigger(0, 2001, model, loader)
        self.assertEqual(construct.call_count, 2)
        self.assertTrue(all(torch.equal(before[key], value) for key, value in model.state_dict().items()))
        self.assertTrue(((poison.trigger_image >= 0) & (poison.trigger_image <= 1)).all())

    def test_neurotoxin_mask_uses_normalized_inputs(self):
        client = object.__new__(NeurotoxinClient)
        client.atk_config = {"aggregate_all_layers": True}
        model = nn.Linear(2, 2, bias=False)
        inputs, labels = torch.tensor([[1., 3.], [2., -1.]]), torch.tensor([0, 1])
        calls = []

        def normalize(x):
            calls.append(1)
            return x * torch.tensor([100., .01])

        nn.functional.cross_entropy(model(normalize(inputs)), labels).backward()
        gradients = model.weight.grad.abs().flatten()
        expected = torch.zeros(4)
        expected[torch.topk(-gradients, 2).indices] = 1
        calls.clear()
        mask = client._compute_grad_mask(model, [(inputs, labels)], ratio=.5, normalization=normalize)
        self.assertEqual(len(calls), 1)
        self.assertTrue(torch.equal(mask[0].flatten(), expected))

    def test_target_only_batches_leave_dynamic_triggers_finite(self):
        loader = DataLoader(TensorDataset(torch.rand(2, 3, 32, 32), torch.tensor([2, 2])), batch_size=2)
        for method in ["a3fl", "cerberus"]:
            poison = instantiate(self.cfg.atk_config.data_poison_config[method],
                                 params=self.cfg.atk_config, save_trigger_at_last=False,
                                 _recursive_=False)
            before = poison.trigger_image.clone()
            poison.search_trigger(0, 2001, TinyNet(), loader)
            self.assertTrue(torch.equal(before, poison.trigger_image))
            self.assertTrue(torch.isfinite(poison.trigger_image).all())
            self.assertFalse(poison.trigger_image.requires_grad)

    def test_lifespan_distinguishes_observed_and_censored_results(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.csv"
            for drop, expected_status, expected_lifespan in [(True, "observed_drop", 3), (False, "right_censored", 4)]:
                with path.open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=["round", "test_clean_acc", "test_backdoor_acc"])
                    writer.writeheader()
                    for number in range(2001, 2105):
                        writer.writerow({"round": number, "test_clean_acc": .9,
                                         "test_backdoor_acc": .4 if drop and number >= 2103 else .8})
                result = summarize_run(path)
                self.assertEqual(result["asr_last10_pct"], 80)
                self.assertEqual(result["lifespan_status"], expected_status)
                self.assertEqual(result["lifespan_rounds"], expected_lifespan)


if __name__ == "__main__":
    unittest.main()
