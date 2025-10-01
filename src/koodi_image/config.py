from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


@dataclass
class PathsConfig:
    base_model: str
    lora: str
    motion_module: str
    output_dir: str = "outputs"
    cache_dir: Optional[str] = None


@dataclass
class PromptConfig:
    main: str
    motion: str = ""
    negative: str = ""


@dataclass
class GenerationConfig:
    steps: int = 24
    guidance_scale: float = 7.5
    width: int = 512
    height: int = 768
    scheduler: str = "dpmpp_2m"
    eta: float = 0.0
    seed: int = 42
    lora_scale: float = 0.75
    precision: str = "fp16"
    use_xformers: bool = True


@dataclass
class MotionConfig:
    num_frames: int = 16
    fps: int = 12
    strength: float = 0.55
    steps: Optional[int] = None
    context_window: Optional[int] = 4
    blend_weight: float = 0.2


@dataclass
class QualityConfig:
    enable_checks: bool = True
    clip_similarity_threshold: float = 0.9
    lpips_min: float = 0.05
    lpips_max: float = 0.15


@dataclass
class ExportConfig:
    format: str = "webp"
    quality: int = 80
    lossless: bool = False


@dataclass
class PipelineConfig:
    paths: PathsConfig
    prompts: PromptConfig
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    export: ExportConfig = field(default_factory=ExportConfig)

    @property
    def output_dir(self) -> Path:
        return Path(self.paths.output_dir).resolve()

    @property
    def cache_dir(self) -> Optional[Path]:
        if self.paths.cache_dir:
            return Path(self.paths.cache_dir).resolve()
        return None


def _nested_update(target: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            target[key] = _nested_update(target[key], value)
        else:
            target[key] = value
    return target


def load_config(config_path: Path, overrides: Optional[Dict[str, Any]] = None) -> PipelineConfig:
    with config_path.open("r", encoding="utf-8") as handle:
        raw: Dict[str, Any] = yaml.safe_load(handle) or {}
    if overrides:
        raw = _nested_update(raw, overrides)

    paths = PathsConfig(**raw["paths"])
    prompts = PromptConfig(**raw["prompts"])
    generation = GenerationConfig(**raw.get("generation", {}))
    motion = MotionConfig(**raw.get("motion", {}))
    quality = QualityConfig(**raw.get("quality", {}))
    export = ExportConfig(**raw.get("export", {}))

    return PipelineConfig(
        paths=paths,
        prompts=prompts,
        generation=generation,
        motion=motion,
        quality=quality,
        export=export,
    )
