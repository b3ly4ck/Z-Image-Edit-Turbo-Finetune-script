#!/usr/bin/env python3
"""
Prepare a dataset with slightly richer auto-captions.

This helper keeps the same img_XXX.png / img_XXX.txt layout as prepare_dataset.py,
but it varies the caption suffix based on the image aspect ratio.

Examples:
    python prepare_dataset_v2.py /path/to/raw/photos
    python prepare_dataset_v2.py /path/to/raw/photos --output dataset_v2 --trigger "ohwx woman"
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image

SUPPORTED_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
TARGET_SIZE = 1024

PORTRAIT_CAPTIONS = [
    "close-up portrait, soft lighting",
    "portrait photo, natural light",
    "headshot, shallow depth of field",
    "face close-up, studio lighting",
    "portrait, looking at camera",
    "close-up, professional photography",
]

HALF_BODY_CAPTIONS = [
    "upper body photo, natural pose",
    "half body portrait, casual pose",
    "waist-up photo, soft bokeh background",
    "medium shot, natural expression",
    "upper body, candid photo",
]

FULL_BODY_CAPTIONS = [
    "full body photo, standing pose",
    "full length portrait, natural setting",
    "full body, fashion photography",
    "full body shot, outdoor",
    "standing pose, casual outfit",
]

LANDSCAPE_CAPTIONS = [
    "outdoor photo, scenic background",
    "lifestyle photo, natural environment",
    "candid shot, outdoor setting",
    "environmental portrait",
]


def classify_shot(img: Image.Image) -> str:
    w, h = img.size
    ratio = h / w if w > 0 else 1.0
    if ratio > 1.35:
        return "portrait"
    if ratio > 1.05:
        return "half_body"
    if ratio < 0.85:
        return "landscape"
    return "full_body"


def get_caption(trigger: str, shot_type: str) -> str:
    pool = {
        "portrait": PORTRAIT_CAPTIONS,
        "half_body": HALF_BODY_CAPTIONS,
        "full_body": FULL_BODY_CAPTIONS,
        "landscape": LANDSCAPE_CAPTIONS,
    }
    desc = random.choice(pool.get(shot_type, HALF_BODY_CAPTIONS))
    return f"{trigger}, {desc}"


def resize_and_save(src: Path, dst: Path, max_side: int) -> Image.Image:
    img = Image.open(src).convert("RGB")
    w, h = img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    img.save(dst, quality=95)
    return img


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a LoRA dataset with simple auto-generated caption variants."
    )
    parser.add_argument("input_dir", help="Directory with raw input images.")
    parser.add_argument("--output", default="dataset_v2", help="Output dataset directory.")
    parser.add_argument("--trigger", default="ohwx woman", help="Caption prefix.")
    parser.add_argument("--max-size", type=int, default=TARGET_SIZE)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in SUPPORTED_EXT)
    if not images:
        print(f"No supported images were found in: {input_dir}")
        return

    print(f"Found {len(images)} images. Processing into {output_dir}...")

    for i, src in enumerate(images, 1):
        dst_name = f"img_{i:03d}.png"
        dst = output_dir / dst_name
        img = resize_and_save(src, dst, args.max_size)
        shot_type = classify_shot(img)
        caption = get_caption(args.trigger, shot_type)
        (output_dir / f"img_{i:03d}.txt").write_text(caption + "\n", encoding="utf-8")
        print(f"  [{i}/{len(images)}] {src.name} -> {dst_name} ({shot_type}: {caption})")

    print()
    print(f"Done. Wrote {len(images)} image/caption pairs to: {output_dir}")


if __name__ == "__main__":
    main()
