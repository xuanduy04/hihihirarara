import math
import os
import sys

import torch
import yaml
from megatron.bridge import AutoBridge

config_path, megatron_path, hf_path = sys.argv[1:]
with open(config_path) as f:
    policy = yaml.safe_load(f)["policy"]

bridge = AutoBridge.from_hf_pretrained(
    policy["model_name"], trust_remote_code=True, **(policy.get("hf_config_overrides") or {})
)
provider = bridge.to_megatron_provider(load_weights=False)
world_size = int(os.environ["WORLD_SIZE"])
tp_split_sizes = (
    provider.num_attention_heads,
    provider.num_query_groups,
    provider.ffn_hidden_size,
    provider.moe_shared_expert_intermediate_size,
    provider.vocab_size,
    provider.mamba_num_heads,
    provider.mamba_num_groups,
)
mp_overrides = {
    "tensor_model_parallel_size": math.gcd(world_size, *filter(None, tp_split_sizes)),
    "expert_model_parallel_size": math.gcd(world_size, provider.num_moe_experts or 1),
    "expert_tensor_parallel_size": 1,
}
for name, size in mp_overrides.items():
    setattr(provider, name, size)
provider.initialize_model_parallel(seed=0)

model = bridge.load_megatron_model(megatron_path, mp_overrides=mp_overrides)
bridge.save_hf_pretrained(model, hf_path, distributed_save=True)
torch.distributed.destroy_process_group()
