from __future__ import annotations

import argparse
import glob
import logging
import os
import shutil
import sys
from pathlib import Path

from tqdm.auto import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _resolve_cache_dirs(patterns: list[str]) -> list[Path]:
    """Resolve glob *patterns* to a sorted, deduplicated list of ``cache`` directories."""
    candidates = {Path(os.path.abspath(p)) for pattern in patterns for p in glob.glob(pattern)}
    cache_dirs = sorted({p if p.name == "cache" else p / "cache" for p in candidates if p.is_dir()})
    if not cache_dirs:
        raise FileNotFoundError(f"No input directories matched patterns: {patterns}")
    return cache_dirs


def main() -> None:
    parser = argparse.ArgumentParser(description="Delete the cache folder of training output folder(s).")
    parser.add_argument(
        "input", nargs="+", type=str, help="Training output folder(s), their cache folder(s), or glob pattern(s)."
    )
    parser.add_argument(
        "--yes",
        "-y",
        action="store_true",
        default=False,
        help="Preemptively confirm deletion of the cache folders (default: false).",
    )

    args = parser.parse_args()

    try:
        cache_dirs = _resolve_cache_dirs(args.input)
    except FileNotFoundError as exc:
        parser.error(str(exc))

    pruned: list[Path] = []
    for cache_dir in cache_dirs:
        if cache_dir.is_dir():
            pruned.append(cache_dir)
        else:
            logger.warning(f"Skipping {cache_dir}: no such directory.")
    if not pruned:
        logger.info("Nothing to delete; exiting.")
        return

    if not args.yes:
        prompt = f"Delete {len(pruned)} cache folder(s)?\nThe cache folders that will be deleted are in:\n" + "".join(
            f"\t{cache_dir.parent.name}\n" for cache_dir in pruned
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

    logger.info(f"Done - deleted {len(pruned)} cache folder(s).")


if __name__ == "__main__":
    main()
