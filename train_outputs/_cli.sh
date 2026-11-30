#!/bin/bash
exp_entries=()
ckpt_entries=()
steps=()
for arg in "$@"; do
  if [[ "${arg}" =~ ^[0-9]+$ ]]; then
    steps+=("${arg}")
  elif [[ "${arg}" =~ /ckpt/step_[0-9]+/*$ ]]; then
    ckpt_entries+=("${arg}")
  elif [[ "${arg}" != --step ]]; then
    exp_entries+=("${arg}")
  fi
done

if [[ ${#exp_entries[@]} -eq 0 && ${#ckpt_entries[@]} -eq 0 ]] \
    || [[ ${#exp_entries[@]} -gt 0 && ${#steps[@]} -eq 0 ]]; then
  printf 'Usage: bash %s EXP_DIR... [--step] STEP...\n' "$0" >&2
  printf '       bash %s EXP_DIR/ckpt/step_STEP...\n' "$0" >&2
  exit 1
fi

step_dirs=()
for entry in "${exp_entries[@]}" "${ckpt_entries[@]}"; do
  pattern="${entry}"
  entry_steps=("${steps[@]}")
  if [[ "${entry}" =~ ^(.*)/ckpt/step_([0-9]+)/*$ ]]; then
    pattern="${BASH_REMATCH[1]}"
    entry_steps=("${BASH_REMATCH[2]}")
  fi
  mapfile -t matches < <(compgen -G "${pattern%/}/")
  if [[ ${#matches[@]} -gt 1 ]]; then
    printf "'%s' matches more than one folder: %s\n" \
      "${pattern}" "${matches[*]}" >&2
    exit 1
  fi
  exp_dir="$(realpath -m "${matches[0]:-${pattern}}")"
  for step in "${entry_steps[@]}"; do
    step_dirs+=("${exp_dir}/ckpt/step_${step}")
  done
done
