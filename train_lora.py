#!/usr/bin/env python3
"""
Small wrapper around Ostris AI Toolkit for Z-Image-Turbo LoRA training.

Examples:
    python train_lora.py
    python train_lora.py --config configs/zimage_lora.yaml
    python train_lora.py --steps 1500
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_TOOLKIT_DIR = REPO_ROOT / "ai-toolkit"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "zimage_lora.yaml"


def resolve_repo_path(value: str, base_dir: Path) -> str:
    path = Path(value)
    if path.is_absolute():
        return str(path)
    return str((base_dir / path).resolve())


def load_config(config_path: Path) -> dict | None:
    try:
        with config_path.open("r", encoding="utf-8") as fh:
            return yaml.safe_load(fh)
    except Exception:
        return None


def prepare_runtime_config(config_path: Path, repo_root: Path) -> tuple[dict, Path]:
    cfg = load_config(config_path)
    if cfg is None:
        raise RuntimeError(f"Failed to parse config: {config_path}")

    process = cfg["config"]["process"][0]
    for dataset in process.get("datasets", []):
        if "folder_path" in dataset:
            dataset["folder_path"] = resolve_repo_path(dataset["folder_path"], repo_root)

    model = process.get("model", {})
    if "name_or_path" in model:
        model["name_or_path"] = resolve_repo_path(model["name_or_path"], repo_root)
    if "assistant_lora_path" in model:
        model["assistant_lora_path"] = resolve_repo_path(model["assistant_lora_path"], repo_root)

    tmp = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".yaml",
        prefix="zimage_lora_runtime_",
        delete=False,
    )
    with tmp:
        yaml.safe_dump(cfg, tmp, sort_keys=False)
    return cfg, Path(tmp.name)


def dataset_dir_from_config(config: dict) -> Path | None:
    """Extract the first dataset folder from an AI Toolkit YAML config object."""
    try:
        datasets = config["config"]["process"][0]["datasets"]
        return Path(datasets[0]["folder_path"])
    except Exception:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Launch Z-Image-Turbo LoRA training through AI Toolkit."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "--toolkit-dir",
        type=Path,
        default=Path(os.environ.get("AI_TOOLKIT_DIR", DEFAULT_TOOLKIT_DIR)),
        help="Path to the local ai-toolkit clone.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help=(
            "Optional OVERRIDE_STEPS environment variable. "
            "Some AI Toolkit versions ignore it, so edit the YAML 'steps' value if needed."
        ),
    )
    args = parser.parse_args()

    toolkit_dir = args.toolkit_dir.resolve()
    toolkit_python = toolkit_dir / "venv" / "bin" / "python"

    if not toolkit_dir.is_dir():
        print(f"AI Toolkit was not found at: {toolkit_dir}")
        print("Clone it with: git clone https://github.com/ostris/ai-toolkit.git ai-toolkit")
        sys.exit(1)

    if not toolkit_python.is_file():
        print(f"AI Toolkit venv was not found at: {toolkit_python}")
        print("Create it with:")
        print("  cd ai-toolkit")
        print("  python3 -m venv venv")
        print("  source venv/bin/activate")
        print("  pip install -r requirements.txt")
        sys.exit(1)

    if not args.config.is_file():
        print(f"Config file was not found: {args.config}")
        sys.exit(1)

    try:
        config_data, runtime_config = prepare_runtime_config(args.config, REPO_ROOT)
    except RuntimeError as exc:
        print(str(exc))
        sys.exit(1)

    dataset_dir = dataset_dir_from_config(config_data) or (REPO_ROOT / "dataset")
    images = list(dataset_dir.glob("*.png")) + list(dataset_dir.glob("*.jpg"))
    if not images:
        print(f"Dataset appears to be empty: {dataset_dir}")
        print("Prepare a dataset first, for example:")
        print("  python prepare_dataset.py /path/to/raw_images --output dataset")
        sys.exit(1)

    cmd = [str(toolkit_python), "run.py", str(runtime_config)]
    env = os.environ.copy()
    if args.steps is not None:
        env["OVERRIDE_STEPS"] = str(args.steps)

    print(f"Config:   {args.config.resolve()}")
    print(f"Dataset:  {len(images)} images in {dataset_dir.resolve()}")
    print(f"Toolkit:  {toolkit_dir}")
    print(f"Command:  {' '.join(cmd)}")
    print("=" * 60)

    try:
        result = subprocess.run(cmd, cwd=str(toolkit_dir), env=env)
    finally:
        try:
            runtime_config.unlink(missing_ok=True)
        except Exception:
            pass
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()
