#!/usr/bin/env python3
"""
Prepare a simple LoRA dataset for Z-Image-Turbo.

The script resizes each image so the longest side is at most 1024 px,
stores it as img_XXX.png, and creates a matching img_XXX.txt caption file.

Examples:
    python prepare_dataset.py /path/to/raw/photos
    python prepare_dataset.py /path/to/raw/photos --trigger "mytoken woman"
    python prepare_dataset.py /path/to/raw/photos --output dataset_identity
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
TARGET_SIZE = 1024


def resize_and_save(src: Path, dst: Path, max_side: int = TARGET_SIZE) -> None:
    img = Image.open(src).convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    img.save(dst, quality=95)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a basic LoRA dataset.")
    parser.add_argument("input_dir", help="Directory with raw input images.")
    parser.add_argument("--output", default="dataset", help="Output dataset directory.")
    parser.add_argument(
        "--trigger",
        default="ohwx woman",
        help="Caption prefix written into every .txt file.",
    )
    parser.add_argument(
        "--max-size",
        type=int,
        default=TARGET_SIZE,
        help="Maximum image side in pixels.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXT)
    if not images:
        print(f"No supported images were found in: {input_dir}")
        return

    print(f"Found {len(images)} images. Processing...")

    for i, img_path in enumerate(images, 1):
        dst_name = f"img_{i:03d}.png"
        dst_path = output_dir / dst_name
        resize_and_save(img_path, dst_path, max_side=args.max_size)

        caption_path = output_dir / f"img_{i:03d}.txt"
        caption_path.write_text(args.trigger.strip() + "\n", encoding="utf-8")
        print(f"  [{i}/{len(images)}] {img_path.name} -> {dst_name}")

    print()
    print(f"Done. Wrote {len(images)} image/caption pairs to: {output_dir}")
    print(f"Trigger phrase: {args.trigger!r}")


if __name__ == "__main__":
    main()
