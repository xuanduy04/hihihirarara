#!/bin/bash

model_path="$1"
num_gpus="$2"
port="$3"

arch="$(python3 -c 'import json, sys; print(json.load(sys.stdin)["architectures"][0])' \
  < "${model_path}/config.json")"

tp=1
case "${arch}" in
  Qwen3ForCausalLM)
    model_args=(--reasoning-parser qwen3)
    ;;
  Qwen3MoeForCausalLM)
    model_args=(--enable-expert-parallel --max-num-batched-tokens 2048 --max-cudagraph-capture-size 2048 --reasoning-parser qwen3)
    ;;
  NemotronHForCausalLM)
    model_args=(--trust-remote-code --mamba-ssm-cache-dtype float32 --reasoning-parser qwen3)
    ;;
  Glm4MoeLiteForCausalLM | DeepseekV3ForCausalLM)
    model_args=(--enable-expert-parallel --max-num-batched-tokens 2048 --max-cudagraph-capture-size 2048 --reasoning-parser glm45)
    ;;
  MistralForCausalLM)
    tp=2
    model_args=(--reasoning-parser mistral)
    ;;
  *)
    printf 'Unsupported architecture: %s\n' "${arch}" >&2
    exit 1
    ;;
esac

(( num_gpus % tp == 0 )) || tp=1

VLLM_USE_V2_MODEL_RUNNER=0 VLLM_USE_RUST_FRONTEND=0 vllm serve "${model_path}" \
  --port "${port}" \
  --tensor-parallel-size "${tp}" \
  --data-parallel-size "$((num_gpus / tp))" \
  --api-server-count 1 \
  --performance-mode throughput \
  --gpu-memory-utilization 0.9567 \
  --max-num-seqs 1024 \
  --max-model-len 9216 \
  --stream-interval 16 \
  --disable-uvicorn-access-log \
  "${model_args[@]}"
