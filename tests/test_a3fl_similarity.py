"""A3FL similarity must support convolution names beyond ResNet's conv* names."""

import unittest
from unittest.mock import patch

import torch
from omegaconf import OmegaConf
from torch import nn

from backfed.poisons import A3FL


class FeaturesNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 2, kernel_size=1), nn.ReLU())
        self.classifier = nn.Linear(2, 10)

    def forward(self, inputs):
        return self.classifier(self.features(inputs).mean(dim=(2, 3)))


class ResNetStyleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 2, kernel_size=1)
        self.classifier = nn.Linear(2, 10)

    def forward(self, inputs):
        return self.classifier(self.conv1(inputs).mean(dim=(2, 3)))


class LinearNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = nn.Linear(3, 10)

    def forward(self, inputs):
        return self.classifier(inputs.mean(dim=(2, 3)))


class A3FLSimilarityTests(unittest.TestCase):
    def setUp(self):
        device_patch = patch("torch.cuda.is_available", return_value=False)
        device_patch.start()
        self.addCleanup(device_patch.stop)
        params = OmegaConf.create({
            "dataset": "CIFAR10", "num_classes": 10, "attack_type": "all2one",
            "target_class": 2, "poison_ratio": .25,
        })
        self.poison = A3FL(params, save_trigger_at_last=False, dm_adv_epochs=1,
                           trigger_size=5, location="top_left", x_margin=2, y_margin=2)
        self.loader = [(torch.rand(2, 3, 32, 32), torch.tensor([0, 1]))]

    def assert_valid_similarity(self, model):
        before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
        adversarial, similarity = self.poison.get_adv_model(model, self.loader)
        self.assertTrue(torch.isfinite(similarity).item())
        self.assertFalse(similarity.requires_grad)
        self.assertTrue(-1 <= similarity.item() <= 1)
        self.assertTrue(all(torch.equal(before[name], parameter) for name, parameter in model.named_parameters()))
        return adversarial, similarity

    def test_vgg_style_features_convolution_names_are_supported(self):
        self.assert_valid_similarity(FeaturesNet())

    def test_resnet_style_names_keep_convolution_only_similarity(self):
        model = ResNetStyleNet()
        adversarial, similarity = self.assert_valid_similarity(model)
        with torch.no_grad():
            expected = torch.stack([
                nn.functional.cosine_similarity(original.flatten(), updated.flatten(), dim=0)
                for original, updated in zip(model.conv1.parameters(), adversarial.conv1.parameters())
            ]).mean()
        self.assertTrue(torch.allclose(similarity, expected))

    def test_model_without_convolutions_falls_back_to_all_parameters(self):
        self.assert_valid_similarity(LinearNet())

    def test_zero_convolution_weights_do_not_produce_nan(self):
        model = ResNetStyleNet()
        with torch.no_grad():
            for parameter in model.conv1.parameters():
                parameter.zero_()
        self.assert_valid_similarity(model)


if __name__ == "__main__":
    unittest.main()
