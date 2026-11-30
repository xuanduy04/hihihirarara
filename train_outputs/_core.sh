#!/bin/bash

print_log_table() {
  cells=('EXP dir' step state "$@")
  exp_width=0
  step_width=0
  for ((i = 0; i < ${#cells[@]}; i += 3)); do
    if (( ${#cells[i]} > exp_width )); then
      exp_width=${#cells[i]}
    fi
    if (( ${#cells[i + 1]} > step_width )); then
      step_width=${#cells[i + 1]}
    fi
  done
  printf "%-${exp_width}s | %-${step_width}s | %s\n" "${cells[@]}"
}
