"""Generate/reuse a shared schedule without loading data, models, or Ray.

Run: python -m experiments.generate_client_schedule [Hydra overrides]
"""

import argparse
from pathlib import Path

from hydra import compose, initialize_config_dir

from backfed.client_manager import ClientManager
from backfed.utils.system_utils import set_attack_config


class Benign:
    pass


class Malicious:
    pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-name", default="cifar10")
    args, overrides = parser.parse_known_args()
    root = Path(__file__).resolve().parents[1]
    with initialize_config_dir(version_base=None, config_dir=str(root / "config")):
        cfg = compose(config_name=args.config_name, overrides=overrides)
    if (cfg.no_attack or cfg.atk_config.selection_scheme != "multi-adversary"
            or cfg.atk_config.poison_frequency != "multi-shot" or not cfg.client_schedule.enabled):
        parser.error("Choose an enabled shared multi-shot, multi-adversary configuration")
    set_attack_config(cfg)
    manager = ClientManager(cfg, Benign, Malicious, start_round=cfg.client_schedule.start_round)
    print(f"Malicious pool: {list(manager.malicious_clients)}")
    print(f"JSON: {manager.schedule_path}")
    print(f"CSV: {Path(manager.schedule_path).with_suffix('.csv')}")
    print(f"SHA256: {manager.schedule_digest}")


if __name__ == "__main__":
    main()
