#!/usr/bin/env bash
# Train from scratch; pass Hydra overrides after the script name.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON_BIN:-python}"
exec "$python_bin" main.py --config-name cifar10_a3fl_pretrain "$@"
