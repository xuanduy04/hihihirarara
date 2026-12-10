from __future__ import annotations

import argparse
import glob
import logging
import os
import re
import shutil
import sys
from pathlib import Path

from tqdm.auto import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

STEP_DIR_PATTERN = re.compile(r"step_(\d+)")


def _preprocess_underscore_args(argv: list[str]) -> list[str]:
    """Replace underscores with hyphens in ``--arg_name`` / ``--arg_name=val`` prefixes.

    argparse normalises ``-`` and ``_`` internally, so ``--output-path`` and ``--output_path`` would normally map to
    different destinations.  This function rewrites ``_`` to ``-`` in the leading ``--key`` portion so that argparse
    treats both spellings identically.
    """
    out: list[str] = []
    for arg in argv:
        if arg.startswith("--") and "=" in arg:
            key, _, val = arg.partition("=")
            arg = key.replace("_", "-") + "=" + val
        elif arg.startswith("--"):
            arg = arg.replace("_", "-")
        out.append(arg)
    return out


def _resolve_ckpt_dirs(patterns: list[str]) -> list[Path]:
    """Resolve glob *patterns* to a sorted, deduplicated list of ``ckpt`` directories."""
    candidates = {Path(os.path.abspath(p)) for pattern in patterns for p in glob.glob(pattern)}
    ckpt_dirs = sorted({p if p.name == "ckpt" else p / "ckpt" for p in candidates if p.is_dir()})
    if not ckpt_dirs:
        raise FileNotFoundError(f"No input directories matched patterns: {patterns}")
    return ckpt_dirs


def _scan_pass(
    ckpt_dirs: list[Path], key_steps: set[int], divisible_by: int | None
) -> tuple[list[Path], dict[Path, list[int]]]:
    """Split the ``step_<i>`` folders of *ckpt_dirs* into kept steps and folders to delete."""
    pruned: list[Path] = []
    kept: dict[Path, list[int]] = {}
    for ckpt_dir in ckpt_dirs:
        if not ckpt_dir.is_dir():
            logger.warning(f"Skipping {ckpt_dir}: no such directory.")
            continue
        steps = {
            int(m.group(1)): Path(entry.path)
            for entry in os.scandir(ckpt_dir)
            if (m := STEP_DIR_PATTERN.fullmatch(entry.name)) and entry.is_dir()
        }
        if not steps:
            continue
        max_step = max(steps)
        kept_steps = {i for i in steps if i in key_steps or (divisible_by and i % divisible_by == 0) or i == max_step}
        kept_steps |= {max(i for i in steps if i < k) for k in key_steps - steps.keys() if k > min(steps)}
        kept[ckpt_dir] = sorted(kept_steps)
        pruned.extend(path for i, path in steps.items() if i not in kept_steps)
    return pruned, kept


def main() -> None:
    sys.argv = _preprocess_underscore_args(sys.argv)

    parser = argparse.ArgumentParser(
        description="Delete the step_<i> checkpoint folders of training output folder(s), except the kept steps."
    )
    parser.add_argument(
        "input", nargs="+", type=str, help="Training output folder(s), their ckpt folder(s), or glob pattern(s)."
    )
    parser.add_argument(
        "--key-step",
        nargs="+",
        type=int,
        default=[],
        help="Step(s) to keep. A missing step keeps the closest earlier step instead.",
    )
    parser.add_argument("--divisible-by", type=int, default=None, help="Keep the steps divisible by this number.")
    parser.add_argument(
        "--yes",
        "-y",
        action="store_true",
        default=False,
        help="Preemptively confirm deletion of the checkpoint folders (default: false).",
    )

    args = parser.parse_args()
    if not args.key_step and args.divisible_by is None:
        parser.error("At least one of --key-step and --divisible-by is required.")
    if args.divisible_by is not None and args.divisible_by <= 0:
        parser.error(f"--divisible-by must be positive, got: {args.divisible_by}")

    try:
        ckpt_dirs = _resolve_ckpt_dirs(args.input)
    except FileNotFoundError as exc:
        parser.error(str(exc))

    pruned, kept = _scan_pass(ckpt_dirs, set(args.key_step), args.divisible_by)
    if not pruned:
        logger.info("Nothing to delete; exiting.")
        return

    if not args.yes:
        prompt = f"Delete {len(pruned)} checkpoint folder(s)?\n" + "".join(
            f"The checkpoints that will be kept in {ckpt_dir.parent.name} are:\n\t{steps}\n"
            for ckpt_dir, steps in kept.items()
        )
        try:
            response = input(prompt + "Type [y]es/[n]o: ").strip().lower()
        except EOFError:
            response = ""
        if response not in ("y", "yes"):
            logger.info("Deletion not confirmed; exiting.")
            sys.exit(0)

    for path in tqdm(pruned, desc="Deleting"):
        shutil.rmtree(path)

    logger.info(f"Done - deleted {len(pruned)} checkpoint folder(s).")


if __name__ == "__main__":
    main()
