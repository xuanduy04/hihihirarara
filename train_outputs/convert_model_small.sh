#!/bin/bash

# This script is slower for large models but is faster for <=4B 

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NEMO_RL_BASE_DIR="${ROOT_DIR}/train_codebase"

source "$(dirname "${BASH_SOURCE[0]}")/_cli.sh" "$@"
source "$(dirname "${BASH_SOURCE[0]}")/_core.sh"

source "${NEMO_RL_BASE_DIR}/custom_utils/utils_training/use_custom_opt.sh" \
  "${NEMO_RL_BASE_DIR}"

report=()
for step_dir in "${step_dirs[@]}"; do
  exp_dir="${step_dir%/ckpt/*}"
  hf_ckpt_dir="${ROOT_DIR}/train_models/${exp_dir##*/}/${step_dir##*/}"
  if [[ ! -f "${step_dir}/config.yaml" ]]; then
    state=skip
  elif [[ -e "${hf_ckpt_dir}" ]]; then
    state="output exists"
  elif python-MegatronPolicyWorker \
      "${NEMO_RL_BASE_DIR}/examples/converters/convert_megatron_to_hf.py" \
      --config "${step_dir}/config.yaml" \
      --megatron-ckpt-path "${step_dir}/policy/weights" \
      --hf-ckpt-path "${hf_ckpt_dir}"; then
    state=done
  else
    state=ERROR
  fi
  report+=("${exp_dir##*/}" "${step_dir##*/step_}" "${state}")
done
print_log_table "${report[@]}"
