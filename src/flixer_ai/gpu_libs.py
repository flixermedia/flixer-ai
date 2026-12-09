from __future__ import annotations

import asyncio
import logging
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger("flixer_ai.gpu_libs")


def detect_nvidia_gpu() -> bool:
    """Return True if an NVIDIA GPU device or working nvidia-smi is present."""
    if os.getenv("FLIXER_AI_FORCE_GPU_DETECTED", "").strip().lower() in {"1", "true", "yes"}:
        return True
    if Path("/dev/nvidia0").exists():
        return True
    smi = shutil.which("nvidia-smi")
    if not smi:
        return False
    try:
        res = subprocess.run([smi, "-L"], capture_output=True, text=True, timeout=3, check=False)
        return res.returncode == 0 and "GPU " in res.stdout
    except Exception:
        return False


class GpuLibsManager:
    """Manages on-demand installation of CUDA PyTorch and onnxruntime-gpu into /data/ai/gpu-libs."""

    def __init__(self, data_dir: Path) -> None:
        self.gpu_libs_dir = data_dir / "ai" / "gpu-libs"
        self.ready_marker = self.gpu_libs_dir / ".ready"
        self._lock = threading.Lock()
        self._gpu_detected = detect_nvidia_gpu()
        self._status = "ready" if self.is_installed() else ("not_installed" if self._gpu_detected else "not_needed")
        self._progress = 100 if self.is_installed() else 0
        self._stage = (
            "GPU libraries installed"
            if self.is_installed()
            else ("GPU detected; awaiting admin installation" if self._gpu_detected else "CPU mode")
        )
        self._error: str | None = None
        self._requires_restart = False
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = set()

    def is_installed(self) -> bool:
        return self.ready_marker.is_file()

    def gpu_detected(self) -> bool:
        return self._gpu_detected

    def is_ai_allowed(self) -> bool:
        """Gate AI features when a GPU is detected but gpu-libs have not been installed yet."""
        return (not self._gpu_detected) or self.is_installed()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "gpuDetected": self._gpu_detected,
                "installed": self.is_installed(),
                "aiAllowed": self.is_ai_allowed(),
                "status": self._status,
                "progress": self._progress,
                "stage": self._stage,
                "error": self._error,
                "requiresRestart": self._requires_restart,
            }

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        with self._lock:
            self._subscribers.add((loop, queue))
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._subscribers = {(loop, q) for loop, q in self._subscribers if q is not queue}

    def _emit(self) -> None:
        payload = self.status()
        with self._lock:
            subs = list(self._subscribers)
        for loop, queue in subs:
            if not loop.is_closed():
                loop.call_soon_threadsafe(queue.put_nowait, payload)

    def _set_state(self, *, status: str, progress: int, stage: str, error: str | None = None, requires_restart: bool | None = None) -> None:
        with self._lock:
            self._status = status
            self._progress = progress
            self._stage = stage
            self._error = error
            if requires_restart is not None:
                self._requires_restart = requires_restart
        self._emit()

    def _run_pip_install(self) -> None:
        self.gpu_libs_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "--upgrade",
            "--target",
            str(self.gpu_libs_dir),
            "onnxruntime-gpu>=1.20,<2",
            "torch",
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            lower = line.lower()
            if lower.startswith("collecting "):
                self._set_state(status="installing", progress=25, stage=line[:120])
            elif lower.startswith("downloading "):
                self._set_state(status="installing", progress=55, stage=line[:120])
            elif "installing collected packages" in lower:
                self._set_state(status="installing", progress=85, stage="Installing collected CUDA packages...")
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"pip install exited with status {rc}")

    async def start_install(self) -> dict[str, Any]:
        with self._lock:
            if self._status == "installing":
                return self.status()
            if self.is_installed():
                self._status = "ready"
                self._progress = 100
                self._stage = "GPU libraries installed"
                self._error = None
                return self.status()
        self._set_state(status="installing", progress=5, stage="Preparing GPU library installation...")
        asyncio.create_task(self._install_task())
        return self.status()

    async def _install_task(self) -> None:
        try:
            self._set_state(status="installing", progress=10, stage="Downloading CUDA runtime & PyTorch...")
            await asyncio.to_thread(self._run_pip_install)
            self._set_state(status="installing", progress=95, stage="Activating GPU libraries...")
            self.ready_marker.write_text("ready\n", encoding="utf-8")
            path_str = str(self.gpu_libs_dir)
            if path_str not in sys.path:
                sys.path.insert(0, path_str)
            already_loaded = any(mod in sys.modules for mod in ("torch", "onnxruntime", "ctranslate2"))
            self._set_state(
                status="ready",
                progress=100,
                stage="GPU libraries installed",
                error=None,
                requires_restart=already_loaded,
            )
            logger.info("Installed GPU libraries into %s (requiresRestart=%s)", self.gpu_libs_dir, already_loaded)
        except Exception as exc:
            logger.warning("Failed to install GPU libraries: %s", exc)
            self._set_state(
                status="failed",
                progress=0,
                stage="GPU library installation failed",
                error=str(exc),
            )
