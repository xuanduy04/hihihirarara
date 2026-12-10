import sys
import re


FORMALLY_NAMED_ADVANTAGE_ESTIMATORS: dict[str, dict[str, str | bool]] = {
    # Prompt-level baseline
    "rloo": {  # RLOO (https://arxiv.org/abs/2402.14740)
        "name": "reinforce++",
        "normalize_rewards": False,
        "minus_baseline": True,
        "use_leave_one_out_baseline": True,
        "per_environment": False
    },
    "drgrpo": {  # DR. GRPO (https://arxiv.org/abs/2503.20783)
        # With per-env normalization, also called Task-level Mean Normalization (https://arxiv.org/abs/2605.19577)
        "name": "grpo",
        "minus_baseline": True,
        "normalize_rewards": False
    },
    "krpo": {  # KRPO (https://arxiv.org/abs/2505.07527)
        "name": "krpo"
        # Related work, and has an interesting usage of Kalman filters.
        # NOTE: normalization has not been removed in current implementation.
    },

    # Batch-level baselines
    # (Ablations. Run only on Qwen3-1.7B, we know that these are worse than their respective "per-env" variants)
    "reinforce++": {  # REINFORCE++ (https://arxiv.org/abs/2501.03262v1)
        "name": "reinforce++",
        "normalize_rewards": False,
        "minus_baseline": True,
        "batch_level_baseline": True,
        "per_environment": False
    },
    "jspo": {  # JSPO (https://arxiv.org/abs/2511.03710)
        "name": "jspo",
        "per_environment": False
    },
    # Batch-level baseline with history 
    # (Similar to "Batch-level baselines", we know this doesn't perform as good as its per-env variant)
    "ebpo": {  # EBPO (https://arxiv.org/abs/2602.05165)
        "name": "ebpo",
        "normalize_rewards": False,  # for a fair comparison between baselines, we do not do post normalization
        "per_environment": False
    },

    # Multi-task baselines
    "reinforce++perenv": {  # REINFORCE++ (per-env variant)
        # With per-env normalization, also called Task Advantage Normalization (https://arxiv.org/abs/2510.04206)
        # With per-env normalization, but removing the baseline, also called Task-Relative REINFORCE++ (https://arxiv.org/abs/2505.03335) (TRR++ doesn't use a baseline, according to the official implementation)
        "name": "reinforce++",
        "normalize_rewards": False,
        "minus_baseline": True,
        "batch_level_baseline": True,
        "per_environment": True
    },
    "jspoperenv": {  # JSPO (per-env variant)
        "name": "jspo",
        "per_environment": True
    },
    # Multi-task baselines with history
    "ebpoperenv": {  # EBPO (per-env variant)
        "name": "ebpo",
        "normalize_rewards": False,
        "per_environment": True
    },
    "rae": {  # Role-conditioned Advantage Estimation, from SPIRAL (https://arxiv.org/abs/2506.24119)
        "name": "rae"
    },
    "test": {
        "name": "test"
    },
}  # fmt: skip


ALTERNATE_FORMALLY_NAMED_ADVANTAGE_ESTIMATORS: dict[str, str] = {
    "grpo":"drgrpo",
    "jspoenv": "jspoperenv",
    "ebpoenv": "ebpoperenv",
    "rolecondition": "rae",
    "roleconditioned": "rae",
}  # fmt: skip


def get_advantage_estimator_config(formal_advantage_estimator_name: str):
    normalized_name = re.sub(r"[\s._-]+", "", formal_advantage_estimator_name.lower()).replace("environment", "env")

    while normalized_name in ALTERNATE_FORMALLY_NAMED_ADVANTAGE_ESTIMATORS:
        normalized_name = ALTERNATE_FORMALLY_NAMED_ADVANTAGE_ESTIMATORS[normalized_name]

    if normalized_name in FORMALLY_NAMED_ADVANTAGE_ESTIMATORS:
        return normalized_name, FORMALLY_NAMED_ADVANTAGE_ESTIMATORS[normalized_name]
    else:
        raise ValueError(
            f"Invalid advantage_estimator name: {formal_advantage_estimator_name} ({normalized_name=})\n"
            f"Supported estimators are: {sorted(FORMALLY_NAMED_ADVANTAGE_ESTIMATORS.keys())}\n"
            f"    with alternate names: {sorted(ALTERNATE_FORMALLY_NAMED_ADVANTAGE_ESTIMATORS.keys())}"
        )


if __name__ == "__main__":
    name, config = get_advantage_estimator_config(sys.argv[1])
    print(name, "++grpo.advantage_estimator={" + ",".join(f"{k}:{v}" for k, v in config.items()) + "}")
