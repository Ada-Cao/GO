"""CPU-only benign-training check using the existing round-2000 checkpoint.

Compare original batching with merged tails on identical cached augmentations;
do not optimize a trigger, run attacks, or overwrite experiment checkpoints.
"""
import argparse
import hashlib
import json
import os
import pickle
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MPLCONFIGDIR", "/tmp/backfed-stability-mpl")
import torch
from hydra import compose, initialize_config_dir
from torch.utils.data import DataLoader, SequentialSampler, Subset
from torchvision.datasets import CIFAR10

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backfed.datasets.batch_sampler import MergeSmallTailBatchSampler
from backfed.datasets.fl_dataloader import FL_DataLoader
from backfed.models.resnet_cifar import ResNet18
from backfed.utils.model_utils import get_normalization


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "config")):
        cfg = compose(config_name="cifar10", overrides=["client_config.min_train_batch_size=16"])
    # This optional batching probe always uses the certified clean model,
    # independently of the user's currently selected comparison checkpoint.
    checkpoint_path = ROOT / cfg.baseline_checkpoint_path
    digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert checkpoint["server_round"] == 2000
    assert checkpoint["checkpoint_role"] == "clean_attack_baseline"
    with (ROOT / "data_splits/independent_v1_ff9465b67c288da4.pkl").open("rb") as stream:
        partition = pickle.load(stream)
    transform = FL_DataLoader(cfg).train_transform
    dataset = CIFAR10(str(ROOT / "data/CIFAR10"), train=True, download=False, transform=transform)
    normalization = get_normalization("CIFAR10")
    minimum = cfg.client_config.min_train_batch_size
    batch_size = cfg.client_config.batch_size
    total = 0
    smallest = batch_size
    for ids in partition.values():
        sampler = MergeSmallTailBatchSampler(SequentialSampler(ids), batch_size, minimum)
        batches = list(sampler)
        assert [i for batch in batches for i in batch] == list(range(len(ids)))
        total += sum(map(len, batches))
        smallest = min(smallest, *map(len, batches))
    assert total == 50000
    assert smallest >= minimum
    result = {"checkpoint": str(checkpoint_path), "checkpoint_sha256": digest,
        "device": "cpu", "partition_samples_preserved": total,
        "clients_checked": len(partition), "smallest_training_batch": smallest,
        "minimum_configured": minimum, "comparisons": [],
        "note": "Benign local mechanism check, not a replay of the completed attack trajectories."}

    for client_id in [60, 41, 69]:
        torch.manual_seed(123)
        loader = DataLoader(Subset(dataset, partition[client_id]), batch_size=batch_size, shuffle=True)
        epochs = [[(x.clone(), y.clone()) for x, y in loader]
                  for _ in range(cfg.client_config.local_epochs)]
        for merge_tail in [False, True]:
            model = ResNet18()
            model.load_state_dict(checkpoint["model_state"])
            model.train()
            optimizer = torch.optim.SGD(model.parameters(), lr=cfg.client_config.lr,
                momentum=cfg.client_config.momentum, weight_decay=cfg.client_config.weight_decay)
            criterion = torch.nn.CrossEntropyLoss(label_smoothing=cfg.client_config.label_smoothing)
            sizes = []
            for batches in epochs:
                if merge_tail:
                    images = torch.cat([x for x, _ in batches])
                    labels = torch.cat([y for _, y in batches])
                    sampler = MergeSmallTailBatchSampler(SequentialSampler(labels), batch_size, minimum)
                    training_batches = [(images[indices], labels[indices]) for indices in sampler]
                else:
                    training_batches = batches
                for images, labels in training_batches:
                    if len(labels) <= 1:
                        continue
                    sizes.append(len(labels))
                    optimizer.zero_grad()
                    loss = criterion(model(normalization(images)), labels)
                    assert bool(torch.isfinite(loss))
                    loss.backward()
                    optimizer.step()
            norm = sum((p.detach() - checkpoint["model_state"][name]).square().sum().item()
                for name, p in model.named_parameters()) ** .5
            assert sum(sizes) == len(partition[client_id]) * cfg.client_config.local_epochs
            record = {"client": client_id, "merge_tail": merge_tail, "update_norm": norm,
                      "samples_used": sum(sizes), "batch_sizes": sizes}
            result["comparisons"].append(record)
            print(json.dumps(record), flush=True)
    assert hashlib.sha256(checkpoint_path.read_bytes()).hexdigest() == digest
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved", args.output, flush=True)


if __name__ == "__main__":
    main()
