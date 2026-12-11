#!/usr/bin/env bash
# Shared CIFAR-10 protocol, resumed from the newly pretrained clean checkpoint.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

python_bin="${PYTHON_BIN:-python}"
task_devices="${CUDA_VISIBLE_DEVICES:-0}"
read -r -a methods <<< "${METHODS:-static a3fl neurotoxin dba cerp a3fl_neurotoxin}"
# Default: 10 compromised clients out of 100, with 1 attacker sampled per
# attack round by cifar10_multishot. FRACTIONS still enables explicit sweeps.
read -r -a fractions <<< "${FRACTIONS:-0.1}"
read -r -a seeds <<< "${SEEDS:-0}"
adversary_seed="${ADVERSARY_SEED:-0}"
selection_seed="${CLIENT_SELECTION_SEED:-1}"
log_root="${LOG_DIR:-logs/a3fl_paper}"
batch_log_dir=""
job_index=0

if [[ "${DRY_RUN:-0}" != 1 ]]; then
  mkdir -p -- "$log_root"
  batch_log_dir="$(mktemp -d -- "$log_root/$(date +%Y%m%d_%H%M%S)_XXXXXX")"
  printf 'Console logs: %s\n' "$batch_log_dir"
fi

for task_seed in "${seeds[@]}"; do
  for fraction in "${fractions[@]}"; do
    for method in "${methods[@]}"; do
      no_attack=False
      case "$method" in
        static)          model_poison=base;       data_poison=pattern ;;
        a3fl)            model_poison=base;       data_poison=a3fl ;;
        neurotoxin)      model_poison=neurotoxin; data_poison=pattern ;;
        dba)             model_poison=base;       data_poison=distributed ;;
        cerp)            model_poison=cerberus;   data_poison=cerberus ;;
        a3fl_neurotoxin) model_poison=neurotoxin; data_poison=a3fl ;;
        clean)           model_poison=base;       data_poison=pattern; no_attack=True ;;
        f3ba) printf '%s\n' 'F3BA is not implemented in this repository.' >&2; exit 2 ;;
        *) printf 'Unknown method: %s\n' "$method" >&2; exit 2 ;;
      esac
      command=("$python_bin" main.py --config-name cifar10
        atk_config=cifar10_multishot
        aggregator=unweighted_fedavg aggregator_config.unweighted_fedavg.eta=1.0
        "atk_config.model_poison_method=$model_poison"
        "atk_config.data_poison_method=$data_poison"
        "atk_config.fraction_adversaries=$fraction"
        "atk_config.adversary_seed=$adversary_seed"
        "client_selection_seed=$selection_seed"
        "no_attack=$no_attack" "seed=$task_seed"
        "cuda_visible_devices=\"$task_devices\""
        "num_rounds=${NUM_ROUNDS:-1100}" save_logging=csv
        "dir_tag=a3fl_paper_${method}_fraction_${fraction}_seed_${task_seed}")
      # Default checkpoint comes from cifar10.yaml's shared clean baseline.
      # CHECKPOINT optionally selects an explicit alternative snapshot.
      if [[ -n "${CHECKPOINT:-}" ]]; then
        command+=("checkpoint=$CHECKPOINT")
      fi
      command+=("$@")
      if [[ "${DRY_RUN:-0}" == 1 ]]; then
        printf '%q ' "${command[@]}"
        printf '\n'
        continue
      fi

      job_index=$((job_index + 1))
      printf -v log_name '%03d_%s_fraction_%s_seed_%s.log' \
        "$job_index" "$method" "$fraction" "$task_seed"
      log_file="$batch_log_dir/$log_name"
      {
        printf 'Started: %s\n' "$(date -Iseconds)"
        printf 'Command: '
        printf '%q ' "${command[@]}"
        printf '\n\n'
      } > "$log_file"
      printf '[%s] fraction=%s seed=%s -> %s\n' "$method" "$fraction" "$task_seed" "$log_file"
      # Capture both Python/Ray stdout and stderr. Unbuffered output allows
      # tail -f to follow progress while the terminal shows only job status.
      if PYTHONUNBUFFERED=1 "${command[@]}" >> "$log_file" 2>&1; then
        run_status=0
      else
        run_status=$?
      fi
      printf '\nFinished: %s | exit_status=%s\n' "$(date -Iseconds)" "$run_status" >> "$log_file"
      if [[ "$run_status" != 0 ]]; then
        printf 'FAILED (exit %s): %s\n' "$run_status" "$log_file" >&2
        exit "$run_status"
      fi
      printf 'Completed: %s\n' "$log_file"
    done
  done
done
