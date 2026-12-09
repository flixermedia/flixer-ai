from __future__ import annotations

import os
import sys
from pathlib import Path


def _activate_gpu_libs() -> None:
    data_dir = Path(os.getenv("DATA_DIR", "/data"))
    gpu_libs_dir = data_dir / "ai" / "gpu-libs"
    if (gpu_libs_dir / ".ready").is_file():
        path_str = str(gpu_libs_dir)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)


_activate_gpu_libs()
