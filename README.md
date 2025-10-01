# Koodi Image Pipeline

This project implements the agreed workflow for generating stylistically consistent anime loops: a Stable Diffusion XL base model combined with a LoRA for the static frame, followed by AnimateDiff to add subtle motion and export a short WebP animation.

## Project Layout

```
.
├── configs/
│   └── default.yaml         # Sample configuration (edit or override via CLI)
├── generate.py              # Entry point CLI
├── models/
│   ├── base/                # Place NoobAI-XL-v1.1.safetensors here
│   ├── lora/                # Place niji.safetensors here
│   └── motion/              # Place AnimateDiff motion adapter here
├── outputs/                 # Generated keyframe, frames, and animation (auto-created)
└── src/koodi_image/         # Pipeline implementation
```

### Model placement

1. Download `NoobAI-XL-v1.1.safetensors` and copy it to `models/base/NoobAI-XL-v1.1.safetensors`.
2. Download `niji.safetensors` and copy it to `models/lora/niji.safetensors`.
3. Download an AnimateDiff motion adapter compatible with SDXL and extract it to `models/motion/animatediff-motion-module/` (the directory should contain `diffusion_pytorch_model.bin` or `.safetensors` plus config). Update `configs/default.yaml` if you use a different file or directory name.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

GPU execution is strongly recommended. The pipeline auto-selects `cuda` if available and falls back to CPU.

## Usage

```bash
python generate.py --config configs/default.yaml \
  --main-prompt "1girl, anime illustration, detailed eyes, niji style" \
  --motion-prompt "subtle blink, hair moving slightly" \
  --negative-prompt "lowres, bad hands, bad anatomy, style change" \
  --seed 42 --frames 16 --fps 12 --strength 0.55
```

The CLI writes output to `outputs/run_<timestamp>/`:

- `keyframe.png` – static frame generated with base model + LoRA
- `frames/frame_*.png` – per-frame renders from AnimateDiff
- `animation.webp` – final 1–2 second loop
- `metadata.json` – parameters used for the run

### Configuration

Adjust defaults in `configs/default.yaml` or override parameters through CLI flags. Prompts are split into `main_prompt` (style, character, scene) and `motion_prompt` (micro-expressions, subtle movements). Both share the same negative prompt to enforce stylistic consistency.

## Notes

- Ensure the motion module matches the base model (SDXL in this setup). If you use a different module name, update the `motion_module` path in the config.
- For a tighter style lock, keep `motion_prompt` limited to subtle actions and use `strength` between `0.45` and `0.6`.
- The WebP export uses `imageio` by default; set the `FFMPEG_BINARY` environment variable or install `imageio[ffmpeg]` if you prefer ffmpeg-backed export.

## Troubleshooting

- Missing model files will raise a descriptive error; double-check the paths in `configs/default.yaml`.
- If VRAM is insufficient, try lowering the resolution or disabling `fp16` by setting `precision: fp32` in the config.
- To enforce repeatable outputs, keep the seed fixed (default `42`). Changing it produces alternative variations with the same style.
