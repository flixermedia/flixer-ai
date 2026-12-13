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


VALID_CUDA_VERSIONS = {"auto", "cu121", "cu124", "cu126", "cu128", "latest"}


def detect_driver_cuda_version() -> str | None:
    """Return the host NVIDIA driver's reported CUDA version (e.g. '12.4'), or None."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        res = subprocess.run([smi], capture_output=True, text=True, timeout=3, check=False)
        if res.returncode == 0:
            import re
            match = re.search(r"CUDA Version:\s*(\d+\.\d+)", res.stdout)
            if match:
                return match.group(1)
    except Exception:
        pass
    return None


def resolve_cuda_tag(requested: str = "auto") -> str:
    """Resolve 'auto' or an explicit CUDA tag to a PyTorch wheel tag (cu121/cu124/cu126/cu128/latest)."""
    clean = (requested or "auto").strip().lower()
    if clean in VALID_CUDA_VERSIONS and clean != "auto":
        return clean
    driver_cuda = detect_driver_cuda_version()
    if driver_cuda:
        parts = driver_cuda.split(".")
        major, minor = int(parts[0]), int(parts[1])
        if major >= 13:
            return "latest"
        if (major, minor) >= (12, 8):
            return "cu128"
        if (major, minor) >= (12, 6):
            return "cu126"
        if (major, minor) >= (12, 4):
            return "cu124"
        return "cu121"
    return "cu124"


def detect_nvidia_gpus() -> list[dict[str, Any]]:
    """Return detected NVIDIA GPUs (index, name, memoryMb) via nvidia-smi or device probe."""
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            res = subprocess.run(
                [smi, "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if res.returncode == 0:
                gpus: list[dict[str, Any]] = []
                for line in res.stdout.splitlines():
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 2 and parts[0].isdigit():
                        mem_mb = int(float(parts[2])) if len(parts) >= 3 and parts[2].replace(".", "", 1).isdigit() else None
                        gpus.append({"index": int(parts[0]), "name": parts[1], "memoryMb": mem_mb})
                if gpus:
                    return gpus
        except Exception:
            pass
    if os.getenv("FLIXER_AI_FORCE_GPU_DETECTED", "").strip().lower() in {"1", "true", "yes"} or Path("/dev/nvidia0").exists():
        return [{"index": 0, "name": "NVIDIA GPU", "memoryMb": None}]
    return []


def detect_nvidia_gpu() -> bool:
    """Return True if an NVIDIA GPU device or working nvidia-smi is present."""
    if os.getenv("FLIXER_AI_FORCE_GPU_DETECTED", "").strip().lower() in {"1", "true", "yes"}:
        return True
    if Path("/dev/nvidia0").exists():
        return True
    return len(detect_nvidia_gpus()) > 0


class GpuLibsManager:
    """Manages on-demand installation of CUDA PyTorch and onnxruntime-gpu into /data/ai/gpu-libs."""

    def __init__(self, data_dir: Path) -> None:
        self.gpu_libs_dir = data_dir / "ai" / "gpu-libs"
        self.ready_marker = self.gpu_libs_dir / ".ready"
        self.cuda_marker = self.gpu_libs_dir / ".cuda_version"
        self._lock = threading.Lock()
        self._gpus = detect_nvidia_gpus()
        self._driver_cuda_version = detect_driver_cuda_version()
        self._gpu_detected = len(self._gpus) > 0 or detect_nvidia_gpu()
        self._compute_mode = "auto"
        self._gpu_device_index: int | None = None
        self._cpu_threads = 0
        self._cuda_version = "auto"
        self._pending_cuda_tag = "cu124"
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

    def installed_cuda_version(self) -> str | None:
        if not self.is_installed():
            return None
        try:
            if self.cuda_marker.is_file():
                val = self.cuda_marker.read_text(encoding="utf-8").strip()
                return val or None
        except Exception:
            pass
        return None

    def configure_compute(
        self,
        compute_mode: str = "auto",
        gpu_device_index: int | None = None,
        cpu_threads: int = 0,
        cuda_version: str = "auto",
    ) -> None:
        with self._lock:
            self._compute_mode = compute_mode if compute_mode in {"auto", "gpu", "cpu"} else "auto"
            self._gpu_device_index = gpu_device_index
            self._cpu_threads = max(0, int(cpu_threads))
            self._cuda_version = cuda_version if cuda_version in VALID_CUDA_VERSIONS else "auto"

    def is_ai_allowed(self) -> bool:
        """Gate AI features when a GPU is detected, GPU mode is active, and gpu-libs have not been installed yet."""
        if self._compute_mode == "cpu":
            return True
        return (not self._gpu_detected) or self.is_installed()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "gpuDetected": self._gpu_detected,
                "gpus": list(self._gpus),
                "cpuCores": os.cpu_count() or 1,
                "driverCudaVersion": self._driver_cuda_version,
                "cudaVersion": self._cuda_version,
                "installedCudaVersion": self.installed_cuda_version(),
                "computeMode": self._compute_mode,
                "gpuDeviceIndex": self._gpu_device_index,
                "cpuThreads": self._cpu_threads,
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

    def _run_pip_cmd(self, cmd: list[str], base_progress: int, span: int) -> None:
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
                self._set_state(status="installing", progress=base_progress + int(span * 0.2), stage=line[:120])
            elif lower.startswith("downloading "):
                self._set_state(status="installing", progress=base_progress + int(span * 0.55), stage=line[:120])
            elif "installing collected packages" in lower:
                self._set_state(status="installing", progress=base_progress + int(span * 0.85), stage="Installing collected CUDA packages...")
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"pip install exited with status {rc}")

    def _run_pip_install(self) -> None:
        cuda_tag = self._pending_cuda_tag
        if self.gpu_libs_dir.exists():
            for entry in list(self.gpu_libs_dir.iterdir()):
                if entry.is_dir():
                    shutil.rmtree(entry, ignore_errors=True)
                else:
                    entry.unlink(missing_ok=True)
        self.gpu_libs_dir.mkdir(parents=True, exist_ok=True)

        torch_cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "--upgrade",
            "--target",
            str(self.gpu_libs_dir),
        ]
        if cuda_tag != "latest":
            torch_cmd.extend(["--index-url", f"https://download.pytorch.org/whl/{cuda_tag}"])
        torch_cmd.extend(["torch", "torchvision", "torchaudio"])
        self._run_pip_cmd(torch_cmd, 10, 65)

        ort_pkg = "onnxruntime-gpu>=1.20,<1.22" if cuda_tag.startswith("cu12") else "onnxruntime-gpu>=1.20,<2"
        ort_cmd = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "--upgrade",
            "--target",
            str(self.gpu_libs_dir),
            ort_pkg,
        ]
        self._run_pip_cmd(ort_cmd, 75, 20)

    async def start_install(self, cuda_version: str | None = None, force: bool = False) -> dict[str, Any]:
        target_tag = resolve_cuda_tag(cuda_version or self._cuda_version)
        with self._lock:
            if self._status == "installing":
                return self.status()
            if not force and self.is_installed() and self.installed_cuda_version() == target_tag:
                self._status = "ready"
                self._progress = 100
                self._stage = f"GPU libraries installed ({target_tag})"
                self._error = None
                return self.status()
        self._set_state(status="installing", progress=5, stage=f"Preparing GPU library installation ({target_tag})...")
        asyncio.create_task(self._install_task(target_tag))
        return self.status()

    async def _install_task(self, cuda_tag: str) -> None:
        try:
            self._pending_cuda_tag = cuda_tag
            self._set_state(status="installing", progress=10, stage=f"Downloading PyTorch ({cuda_tag}) & CUDA runtime...")
            await asyncio.to_thread(self._run_pip_install)
            self._set_state(status="installing", progress=95, stage="Activating GPU libraries...")
            self.cuda_marker.write_text(f"{cuda_tag}\n", encoding="utf-8")
            self.ready_marker.write_text("ready\n", encoding="utf-8")
            path_str = str(self.gpu_libs_dir)
            if path_str not in sys.path:
                sys.path.insert(0, path_str)
            already_loaded = any(mod in sys.modules for mod in ("torch", "onnxruntime", "ctranslate2"))
            self._set_state(
                status="ready",
                progress=100,
                stage=f"GPU libraries installed ({cuda_tag})",
                error=None,
                requires_restart=already_loaded,
            )
            logger.info("Installed GPU libraries (%s) into %s (requiresRestart=%s)", cuda_tag, self.gpu_libs_dir, already_loaded)
        except Exception as exc:
            logger.warning("Failed to install GPU libraries: %s", exc)
            self._set_state(
                status="failed",
                progress=0,
                stage="GPU library installation failed",
                error=str(exc),
            )
