from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from koodi_image import LoRAAnimateDiffGenerator, PipelineConfig, load_config
from koodi_image.utils import ensure_directory


def build_overrides(args: argparse.Namespace) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {}
    if args.output_dir:
        overrides.setdefault("paths", {})["output_dir"] = args.output_dir
    if args.main_prompt or args.motion_prompt or args.negative_prompt:
        prompt_overrides: Dict[str, Any] = {}
        if args.main_prompt:
            prompt_overrides["main"] = args.main_prompt
        if args.motion_prompt:
            prompt_overrides["motion"] = args.motion_prompt
        if args.negative_prompt:
            prompt_overrides["negative"] = args.negative_prompt
        overrides["prompts"] = prompt_overrides
    generation_overrides: Dict[str, Any] = {}
    if args.steps is not None:
        generation_overrides["steps"] = args.steps
    if args.guidance_scale is not None:
        generation_overrides["guidance_scale"] = args.guidance_scale
    if args.seed is not None:
        generation_overrides["seed"] = args.seed
    if args.lora_scale is not None:
        generation_overrides["lora_scale"] = args.lora_scale
    if generation_overrides:
        overrides["generation"] = generation_overrides
    motion_overrides: Dict[str, Any] = {}
    if args.frames is not None:
        motion_overrides["num_frames"] = args.frames
    if args.fps is not None:
        motion_overrides["fps"] = args.fps
    if args.strength is not None:
        motion_overrides["strength"] = args.strength
    if args.motion_steps is not None:
        motion_overrides["steps"] = args.motion_steps
    if motion_overrides:
        overrides["motion"] = motion_overrides
    return overrides


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate LoRA-driven AnimateDiff clips")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"), help="Config file path")
    parser.add_argument("--main-prompt", type=str, help="Override main prompt", default=None)
    parser.add_argument("--motion-prompt", type=str, help="Override motion prompt", default=None)
    parser.add_argument("--negative-prompt", type=str, help="Override negative prompt", default=None)
    parser.add_argument("--output-dir", type=str, help="Override output directory", default=None)
    parser.add_argument("--steps", type=int, help="Override text2img steps", default=None)
    parser.add_argument("--guidance-scale", type=float, help="Override guidance scale", default=None)
    parser.add_argument("--seed", type=int, help="Override generation seed", default=None)
    parser.add_argument("--lora-scale", type=float, help="Override LoRA scale", default=None)
    parser.add_argument("--frames", type=int, help="Override number of frames", default=None)
    parser.add_argument("--fps", type=int, help="Override fps", default=None)
    parser.add_argument("--strength", type=float, help="Override AnimateDiff strength", default=None)
    parser.add_argument("--motion-steps", type=int, help="Override AnimateDiff steps", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.config.exists():
        print(f"Config file not found: {args.config}", file=sys.stderr)
        return 1
    overrides = build_overrides(args)
    config: PipelineConfig = load_config(args.config, overrides)
    ensure_directory(config.output_dir)
    generator = LoRAAnimateDiffGenerator(config)
    keyframe = generator.generate_static_keyframe()
    frames = generator.generate_motion_frames()
    outputs = generator.export_results(keyframe, frames)
    print("Generation finished.")
    print(f"Keyframe: {outputs.keyframe_path}")
    print(f"Frames dir: {outputs.frames_dir}")
    print(f"Animation: {outputs.webp_path}")
    print(f"Metadata: {outputs.metadata_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
