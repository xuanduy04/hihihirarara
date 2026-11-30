from pathlib import Path
from typing import Literal


SUPPORTED_DATA_TYPES = Literal["math", "code", "if"]


def get_system_prompt(data_type: SUPPORTED_DATA_TYPES):
    prompts_dir = Path(__file__).parent
    system_prompt_prefix = (prompts_dir / "prefix_common.txt").read_text().strip()
    system_prompt_postfix = (prompts_dir / f"postfix_{data_type}.txt").read_text().strip()

    return (system_prompt_prefix + "\n" + system_prompt_postfix).strip()


if __name__ == "__main__":
    pass
    print("=" * 67)
    for data_type in ["math", "code", "if"]:
        print(f"\tSystem prompt for {data_type} data:")
        print('"""')
        print(get_system_prompt(data_type=data_type))
        print('"""')
        print("=" * 67)
