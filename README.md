# Z-Image-Turbo LoRA Fine-Tuning via AI Toolkit

This repository packages the exact helper toolkit that was used to fine-tune
`Tongyi-MAI/Z-Image-Turbo` with LoRA adapters through
[ostris/ai-toolkit](https://github.com/ostris/ai-toolkit).

It intentionally contains only the reusable training helpers:

- training launcher
- dataset preparation scripts
- example YAML configs
- checkpoint inspection helper
- the `zimage_turbo_training_adapter_v1.safetensors` training adapter

It does **not** include:

- the base `Z-Image-Turbo` model weights
- private datasets
- personal LoRA checkpoints
- unrelated project files

## Pinned stack

- Base model: `Tongyi-MAI/Z-Image-Turbo`
- Local model snapshot tested in the source project: `model_index.json` reported
  `_diffusers_version: 0.36.0.dev0`
- Training backend: `ostris/ai-toolkit`
- Training adapter: `weights/zimage_turbo_training_adapter_v1.safetensors`

If you need full reproducibility, pin an explicit Hugging Face revision when you
download the base model:

```bash
huggingface-cli download Tongyi-MAI/Z-Image-Turbo --local-dir ./models/Z-Image-Turbo --revision main
```

Replace `main` with a specific commit or snapshot revision if you want a fully
locked setup.

## Repository layout

```text
README.md
LICENSE
requirements.txt
train_lora.py
prepare_dataset.py
prepare_dataset_v2.py
select_checkpoint.py
configs/
  zimage_lora.yaml
  zimage_lora_v2_identity.yaml
  zimage_lora_smoketest.yaml
weights/
  zimage_turbo_training_adapter_v1.safetensors
  README.md
```

## Prerequisites

- Linux workstation or server with an NVIDIA GPU
- CUDA-capable PyTorch environment supported by `ai-toolkit`
- Python 3.10+ recommended
- Enough disk space for:
  - the base `Z-Image-Turbo` model
  - AI Toolkit itself
  - dataset copies and output checkpoints

## Install

Clone this repository:

```bash
git clone https://github.com/b3ly4ck/Z-Image-Edit-Turbo-Finetune-script.git
cd Z-Image-Edit-Turbo-Finetune-script
```

Enable Git LFS before pulling or committing `.safetensors` files:

```bash
git lfs install
```

Clone AI Toolkit next to the helper scripts:

```bash
git clone https://github.com/ostris/ai-toolkit.git ai-toolkit
cd ai-toolkit
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cd ..
```

Install the small helper dependencies from this repository:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the base model:

```bash
huggingface-cli download Tongyi-MAI/Z-Image-Turbo --local-dir ./models/Z-Image-Turbo --revision main
```

## Dataset specification

The training configs expect a folder containing matching image/caption pairs:

```text
dataset/
  img_001.png
  img_001.txt
  img_002.png
  img_002.txt
  ...
```

Rules:

- `caption_ext: "txt"` in the YAML must match the real files.
- Every caption should include the trigger phrase that matches `trigger_word`.
- For identity training, keep a stable description block for the character and
  append the scene/pose-specific part per image.
- Fewer clean images often work better than many noisy ones.

### Option A: simple dataset prep

Creates `img_XXX.png` plus a one-line caption with a shared trigger phrase:

```bash
python prepare_dataset.py /path/to/raw_images --output ./dataset --trigger "ohwx woman"
```

### Option B: auto-variant captions

Creates the same file layout, but varies the caption suffix depending on aspect
ratio (portrait / half-body / full-body / landscape):

```bash
python prepare_dataset_v2.py /path/to/raw_images --output ./dataset_v2 --trigger "ohwx woman"
```

## Config files

This repository ships three example configs:

- `configs/zimage_lora.yaml` — short baseline run
- `configs/zimage_lora_v2_identity.yaml` — longer identity-focused run
- `configs/zimage_lora_smoketest.yaml` — quick pipeline sanity check

Each YAML assumes the following relative paths:

- model: `./models/Z-Image-Turbo`
- training adapter: `./weights/zimage_turbo_training_adapter_v1.safetensors`
- dataset: `./dataset`, `./dataset_v2`, or `./dataset_test`

You can either keep the same folder layout or replace those values with absolute
paths on your machine.

## Train

Launch training through the wrapper:

```bash
python train_lora.py --config configs/zimage_lora.yaml
```

You can point it at a different `ai-toolkit` clone:

```bash
python train_lora.py --config configs/zimage_lora_v2_identity.yaml --toolkit-dir /path/to/ai-toolkit
```

### About `--steps`

The launcher exposes `--steps`, but it only sets the `OVERRIDE_STEPS`
environment variable. Some AI Toolkit versions ignore that variable.

If your run does not honor the override, edit the `steps:` value in the YAML.

## Output files

AI Toolkit writes training artifacts to:

```text
ai-toolkit/output/<run_name>/
```

That folder typically contains:

- `.safetensors` checkpoints
- optimizer state
- `samples/` images if sampling is enabled

## Resume training

If `ai-toolkit/output/<run_name>/` already contains checkpoints, AI Toolkit may
resume from the latest one automatically.

That is convenient when the machine reboots, but it is **not** ideal if you
changed the dataset or captions. In that case, start with a fresh output folder.

## Inspect checkpoints

List checkpoints and sample images:

```bash
python select_checkpoint.py --run-name example_identity
```

Print the path for a specific step:

```bash
python select_checkpoint.py --run-name example_identity --select 2500
```

Print the latest available checkpoint path:

```bash
python select_checkpoint.py --run-name example_identity --select best
```

## Run training in the background

If you want the job to survive SSH disconnects:

```bash
setsid nohup python3 -u train_lora.py --config configs/zimage_lora_v2_identity.yaml > train.log 2>&1 &
```

Check progress later:

```bash
tail -f train.log
```

## Notes about the training adapter

The bundled `zimage_turbo_training_adapter_v1.safetensors` is included because
short and medium-length LoRA runs on `Z-Image-Turbo` are significantly more
stable with it than without it. See `weights/README.md` for a short explanation
and attribution.

## Push your own changes

After editing files:

```bash
git add .
git commit -m "Prepare Z-Image-Turbo LoRA fine-tuning toolkit"
git push origin main
```

If your remote repository is still empty:

```bash
git remote add origin https://github.com/b3ly4ck/Z-Image-Edit-Turbo-Finetune-script.git
git branch -M main
git push -u origin main
```
