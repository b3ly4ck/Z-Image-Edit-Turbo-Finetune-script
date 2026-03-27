#!/usr/bin/env python3
"""
Inspect checkpoints and sample images produced by AI Toolkit.

Examples:
    python select_checkpoint.py --run-name example_identity
    python select_checkpoint.py --run-name example_identity --select 2500
    python select_checkpoint.py --run-name example_identity --select best
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "ai-toolkit" / "output"


def find_checkpoints(run_dir: Path) -> list[tuple[int, Path]]:
    if not run_dir.is_dir():
        return []
    results: list[tuple[int, Path]] = []
    for path in sorted(run_dir.iterdir()):
        if path.suffix != ".safetensors":
            continue
        match = re.search(r"_(\d+)\.safetensors$", path.name)
        step = int(match.group(1)) if match else 999999
        results.append((step, path))
    return sorted(results, key=lambda item: item[0])


def show_status(run_dir: Path) -> None:
    checkpoints = find_checkpoints(run_dir)
    if not checkpoints:
        print(f"No checkpoints found in: {run_dir}")
        return

    print(f"=== Checkpoints in {run_dir.name} ({len(checkpoints)}) ===")
    for step, path in checkpoints:
        label = "final" if step == 999999 else f"step {step}"
        size_mb = path.stat().st_size / 1024 / 1024
        print(f"  {label:>10}  {size_mb:7.1f} MB  {path.name}")

    samples_dir = run_dir / "samples"
    if samples_dir.is_dir():
        print("\n=== Sample images directory ===")
        print(samples_dir)
        for sample in sorted(samples_dir.glob("*"))[:20]:
            print(f"  {sample.name}")


def select_checkpoint(run_dir: Path, choice: str) -> int:
    checkpoints = find_checkpoints(run_dir)
    if not checkpoints:
        print(f"No checkpoints found in: {run_dir}")
        return 1

    if choice in {"best", "last"}:
        print(checkpoints[-1][1])
        return 0

    try:
        wanted_step = int(choice)
    except ValueError:
        print("Selection must be an integer step or 'best'.")
        return 1

    for step, path in checkpoints:
        if step == wanted_step:
            print(path)
            return 0

    available = ", ".join(str(step) for step, _ in checkpoints if step != 999999)
    print(f"Step {wanted_step} was not found. Available: {available}")
    return 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect or select LoRA checkpoints.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="AI Toolkit output root directory.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="example_identity",
        help="Run folder name inside the output root.",
    )
    parser.add_argument(
        "--select",
        type=str,
        default=None,
        help="Print the checkpoint path for a given step or 'best'.",
    )
    args = parser.parse_args()

    run_dir = args.output_root / args.run_name
    if args.select:
        sys.exit(select_checkpoint(run_dir, args.select))
    show_status(run_dir)


if __name__ == "__main__":
    main()
