#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

source "${SCRIPT_DIR}/_cli.sh" "$@"
source "${SCRIPT_DIR}/_core.sh"

report=()
for step_dir in "${step_dirs[@]}"; do
  exp_dir="${step_dir%/ckpt/*}"
  hf_ckpt_dir="${ROOT_DIR}/train_models/${exp_dir##*/}/${step_dir##*/}"
  if [[ ! -f "${step_dir}/config.yaml" ]]; then
    state=skip
  elif [[ -e "${hf_ckpt_dir}" ]]; then
    state="output exists"
  elif python-MegatronPolicyWorker -m torch.distributed.run --standalone \
      --nproc_per_node "$(nvidia-smi -L | grep -c ^GPU)" \
      "${SCRIPT_DIR}/_convert_model.py" "${step_dir}/config.yaml" \
      "${step_dir}/policy/weights" "${hf_ckpt_dir}"; then
    state=done
  else
    state=ERROR
  fi
  report+=("${exp_dir##*/}" "${step_dir##*/step_}" "${state}")
done
print_log_table "${report[@]}"
