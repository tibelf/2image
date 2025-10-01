from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from PIL import Image

from .config import PipelineConfig
from .utils import ensure_directory, load_optional_package, set_seed

try:
    from diffusers import (
        AnimateDiffPipeline,
        DDIMScheduler,
        DPMSolverMultistepScheduler,
        EulerAncestralDiscreteScheduler,
        MotionAdapter,
        StableDiffusionXLPipeline,
    )
except ImportError as exc:  # pragma: no cover - informative runtime error
    raise RuntimeError(
        "diffusers is required for the generation pipeline. Install it via `pip install diffusers`."
    ) from exc

SCHEDULER_MAP = {
    "dpmpp_2m": DPMSolverMultistepScheduler,
    "euler_a": EulerAncestralDiscreteScheduler,
    "ddim": DDIMScheduler,
}


@dataclass
class GenerationOutputs:
    keyframe_path: Path
    frames_dir: Path
    webp_path: Path
    metadata_path: Path


class LoRAAnimateDiffGenerator:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = (
            torch.float16
            if self.config.generation.precision.lower() == "fp16" and self.device.type == "cuda"
            else torch.float32
        )
        self.base_pipe: Optional[StableDiffusionXLPipeline] = None
        self.animate_pipe: Optional[AnimateDiffPipeline] = None
        self.motion_adapter: Optional[MotionAdapter] = None
        self.static_latents: Optional[torch.FloatTensor] = None
        self.keyframe_image: Optional[Image.Image] = None

    def _build_scheduler(self, scheduler_name: str, reference_scheduler):
        scheduler_cls = SCHEDULER_MAP.get(scheduler_name.lower())
        if not scheduler_cls:
            raise ValueError(f"Unsupported scheduler '{scheduler_name}'. Available: {list(SCHEDULER_MAP)}")
        config = reference_scheduler.config
        if scheduler_cls is DPMSolverMultistepScheduler:
            scheduler = scheduler_cls.from_config(config, use_karras=True)
        else:
            scheduler = scheduler_cls.from_config(config)
        return scheduler

    def _load_motion_adapter(self) -> MotionAdapter:
        if self.motion_adapter:
            return self.motion_adapter
        motion_path = Path(self.config.paths.motion_module)
        if not motion_path.exists():
            raise FileNotFoundError(f"Motion module not found at {motion_path}")
        if motion_path.is_dir():
            adapter = MotionAdapter.from_pretrained(motion_path, torch_dtype=self.dtype)
        else:
            adapter = MotionAdapter()
            state_dict = torch.load(motion_path, map_location="cpu")
            adapter.load_state_dict(state_dict)
        self.motion_adapter = adapter
        return adapter

    def _load_base_pipeline(self) -> StableDiffusionXLPipeline:
        if self.base_pipe:
            return self.base_pipe
        base_model_path = Path(self.config.paths.base_model)
        if not base_model_path.exists():
            raise FileNotFoundError(f"Base model not found at {base_model_path}")
        pipeline = StableDiffusionXLPipeline.from_single_file(
            base_model_path,
            torch_dtype=self.dtype,
            use_safetensors=True,
        )
        scheduler = self._build_scheduler(self.config.generation.scheduler, pipeline.scheduler)
        pipeline.scheduler = scheduler
        lora_path = Path(self.config.paths.lora)
        if not lora_path.exists():
            raise FileNotFoundError(f"LoRA file not found at {lora_path}")
        try:
            if lora_path.is_dir():
                pipeline.load_lora_weights(lora_path)
            else:
                pipeline.load_lora_weights(lora_path.parent, weight_name=lora_path.name)
            if hasattr(pipeline, "fuse_lora"):
                pipeline.fuse_lora(lora_scale=self.config.generation.lora_scale)
            elif hasattr(pipeline, "set_adapters"):
                pipeline.set_adapters(["default"], [self.config.generation.lora_scale])
        except Exception as exc:  # pragma: no cover - runtime info
            raise RuntimeError(f"Failed to load LoRA from {lora_path}: {exc}") from exc
        if self.config.generation.use_xformers and hasattr(pipeline, "enable_xformers_memory_efficient_attention"):
            try:
                pipeline.enable_xformers_memory_efficient_attention()
            except Exception:
                pass
        pipeline.to(self.device)
        self.base_pipe = pipeline
        return pipeline

    def _build_animate_pipeline(self) -> AnimateDiffPipeline:
        if self.animate_pipe:
            return self.animate_pipe
        base_pipe = self._load_base_pipeline()
        adapter = self._load_motion_adapter()
        animate_pipe = AnimateDiffPipeline.from_pipeline(base_pipe, motion_adapter=adapter)
        animate_pipe.to(self.device)
        scheduler = self._build_scheduler(self.config.generation.scheduler, animate_pipe.scheduler)
        animate_pipe.scheduler = scheduler
        self.animate_pipe = animate_pipe
        return animate_pipe

    def generate_static_keyframe(self) -> Image.Image:
        pipeline = self._load_base_pipeline()
        set_seed(self.config.generation.seed)
        generator = torch.Generator(device=self.device).manual_seed(self.config.generation.seed)
        result = pipeline(
            prompt=self.config.prompts.main,
            negative_prompt=self.config.prompts.negative,
            num_inference_steps=self.config.generation.steps,
            guidance_scale=self.config.generation.guidance_scale,
            width=self.config.generation.width,
            height=self.config.generation.height,
            eta=self.config.generation.eta,
            generator=generator,
            output_type="latent",
            return_dict=True,
        )
        latents = result.images
        decoded = pipeline.decode_latents(latents)
        images = pipeline.image_processor.postprocess(decoded, output_type="pil")
        image: Image.Image = images[0]
        self.static_latents = latents
        self.keyframe_image = image.copy()
        return image

    def generate_motion_frames(self) -> List[Image.Image]:
        if self.static_latents is None:
            raise RuntimeError("Call generate_static_keyframe before generating motion frames")
        animate_pipe = self._build_animate_pipeline()
        generator = torch.Generator(device=self.device).manual_seed(self.config.generation.seed)
        latents = self.static_latents.repeat(self.config.motion.num_frames, 1, 1, 1)
        motion_prompt = self.config.prompts.motion.strip()
        if motion_prompt:
            combined_prompt = f"{self.config.prompts.main}, {motion_prompt}"
        else:
            combined_prompt = self.config.prompts.main
        result = animate_pipe(
            prompt=combined_prompt,
            negative_prompt=self.config.prompts.negative,
            num_inference_steps=self.config.motion.steps or self.config.generation.steps,
            guidance_scale=self.config.generation.guidance_scale,
            num_frames=self.config.motion.num_frames,
            latents=latents,
            generator=generator,
            strength=self.config.motion.strength,
            output_type="pil",
        )
        frames: List[Image.Image] = list(result.frames)
        if frames and self.keyframe_image is not None:
            frames[0] = self.keyframe_image.copy()
        return frames

    def export_results(self, keyframe: Image.Image, frames: List[Image.Image]) -> GenerationOutputs:
        timestamp = int(time.time())
        run_dir = self.config.output_dir / f"run_{timestamp}"
        frames_dir = run_dir / "frames"
        ensure_directory(frames_dir)
        keyframe_path = run_dir / "keyframe.png"
        keyframe.save(keyframe_path)
        for idx, frame in enumerate(frames):
            frame.save(frames_dir / f"frame_{idx:03d}.png")
        webp_path = run_dir / "animation.webp"
        self._export_webp(frames, webp_path)
        metadata = {
            "paths": {
                "base_model": str(Path(self.config.paths.base_model).resolve()),
                "lora": str(Path(self.config.paths.lora).resolve()),
                "motion_module": str(Path(self.config.paths.motion_module).resolve()),
            },
            "prompts": {
                "main": self.config.prompts.main,
                "motion": self.config.prompts.motion,
                "negative": self.config.prompts.negative,
            },
            "generation": {
                "steps": self.config.generation.steps,
                "guidance_scale": self.config.generation.guidance_scale,
                "width": self.config.generation.width,
                "height": self.config.generation.height,
                "eta": self.config.generation.eta,
                "seed": self.config.generation.seed,
                "lora_scale": self.config.generation.lora_scale,
            },
            "motion": {
                "num_frames": self.config.motion.num_frames,
                "fps": self.config.motion.fps,
                "strength": self.config.motion.strength,
                "steps": self.config.motion.steps or self.config.generation.steps,
            },
        }
        metadata_path = run_dir / "metadata.json"
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return GenerationOutputs(
            keyframe_path=keyframe_path,
            frames_dir=frames_dir,
            webp_path=webp_path,
            metadata_path=metadata_path,
        )

    def _export_webp(self, frames: List[Image.Image], target: Path) -> None:
        if not frames:
            raise ValueError("No frames to export")
        try:
            import imageio

            frame_list = [np.array(frame.convert("RGB")) for frame in frames]
            imageio.mimsave(
                target,
                frame_list,
                format="WEBP",
                duration=1 / max(1, self.config.motion.fps),
                loop=0,
                quality=self.config.export.quality,
            )
            return
        except Exception:
            pass
        ffmpeg_path = load_optional_package("ffmpeg")
        if not ffmpeg_path:
            raise RuntimeError("Install imageio[ffmpeg] or provide ffmpeg to export WebP animations")
        temp_dir = target.parent
        cmd = [
            ffmpeg_path,
            "-y",
            "-framerate",
            str(self.config.motion.fps),
            "-i",
            str(temp_dir / "frame_%03d.png"),
            "-loop",
            "0",
            "-lossless",
            "1" if self.config.export.lossless else "0",
            "-quality",
            str(self.config.export.quality),
            str(target),
        ]
        subprocess.run(cmd, check=True)
