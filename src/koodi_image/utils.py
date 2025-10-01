from __future__ import annotations

import importlib.util
import os
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_optional_package(name: str) -> Optional[str]:
    spec = importlib.util.find_spec(name)
    if spec is None:
        return None
    module = importlib.util.module_from_spec(spec)
    loader = spec.loader
    if loader and hasattr(loader, "load_module"):
        loader.load_module(name)
    module_path = getattr(module, "__file__", None)
    if not module_path:
        return None
    if name == "ffmpeg":
        executable = Path(module_path).parent / "bin" / "ffmpeg"
        if executable.exists():
            return str(executable)
    env_path = os.getenv("FFMPEG_BINARY")
    if env_path:
        return env_path
    return None
