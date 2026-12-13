#!/usr/bin/env bash
# Run one attack using the CIFAR-10 checkpoint selected in the native config.
set -euo pipefail

usage() {
  printf 'Usage: bash experiments/run_attack.sh <a3fl|neurotoxin> <log-file>\n'
  printf 'Example: bash experiments/run_attack.sh neurotoxin logs/neurotoxin_fixed.log\n'
}

if [[ $# == 1 && ( "$1" == -h || "$1" == --help ) ]]; then
  usage
  exit 0
fi
if [[ $# != 2 || -z "${2:-}" ]]; then
  usage >&2
  exit 2
fi
method="$1"
case "$method" in
  a3fl) data_poison=a3fl; model_poison=base ;;
  neurotoxin) data_poison=pattern; model_poison=neurotoxin ;;
  *) printf 'Unknown poison method: %s\n' "$method" >&2; usage >&2; exit 2 ;;
esac

# Resolve relative log paths against the caller's directory before changing cwd.
log_file="$2"
if [[ "$log_file" != /* ]]; then
  log_file="$PWD/$log_file"
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
python_bin="${PYTHON_BIN:-python}"
# Use BackFed's native selectors; all other parameters come from cifar10.yaml
# and its defaults, including the complete attack/defense configuration maps.
command=("$python_bin" -u main.py --config-name cifar10
  "atk_config.data_poison_method=$data_poison"
  "atk_config.model_poison_method=$model_poison"
  "dir_tag=${method}_attack")

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf 'Log: %s\n' "$log_file"
  printf '%q ' "${command[@]}"
  printf '\n'
  exit 0
fi
if ! command -v "$python_bin" >/dev/null 2>&1; then
  printf 'Python executable not found: %s\n' "$python_bin" >&2
  exit 127
fi
mkdir -p -- "$(dirname -- "$log_file")"
# Reserve a new file atomically; keep completed and concurrently running logs.
if ! (set -o noclobber; : > "$log_file") 2>/dev/null; then
  printf 'Cannot create log (already exists or is not writable): %s\n' "$log_file" >&2
  exit 1
fi
{
  printf 'Started: %s\n' "$(date -Iseconds)"
  printf 'Poison method: %s\n' "$method"
  printf 'Command: '
  printf '%q ' "${command[@]}"
  printf '\n\n'
} >> "$log_file"
printf 'Attack: %s\nLog: %s\n' "$method" "$log_file"

# Preserve training errors through tee while showing and saving all output.
if PYTHONUNBUFFERED=1 "${command[@]}" 2>&1 | tee -a -- "$log_file"; then
  run_status=0
else
  run_status=$?
fi
printf '\nFinished: %s | exit_status=%s\n' "$(date -Iseconds)" "$run_status" >> "$log_file"
if [[ "$run_status" != 0 ]]; then
  printf 'FAILED (exit %s): %s\n' "$run_status" "$log_file" >&2
else
  printf 'Completed: %s\n' "$log_file"
fi
exit "$run_status"
