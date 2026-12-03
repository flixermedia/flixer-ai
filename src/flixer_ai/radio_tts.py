from __future__ import annotations

import asyncio
import io
import logging
import time
import wave
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger("flixer_ai.radio_tts")

_VOICE_BASE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0"
_IDLE_UNLOAD_SECONDS = 300.0

CATALOG: list[dict[str, str]] = [
    {
        "voiceId": "en_US-lessac-medium",
        "name": "Lessac (US English — Radio Clear)",
        "language": "en_US",
        "path": "en/en_US/lessac/medium/en_US-lessac-medium",
    },
    {
        "voiceId": "en_US-ryan-medium",
        "name": "Ryan (US English — Male Presenter)",
        "language": "en_US",
        "path": "en/en_US/ryan/medium/en_US-ryan-medium",
    },
    {
        "voiceId": "en_US-amy-medium",
        "name": "Amy (US English — Warm Female)",
        "language": "en_US",
        "path": "en/en_US/amy/medium/en_US-amy-medium",
    },
    {
        "voiceId": "en_GB-alan-medium",
        "name": "Alan (UK English — Classic FM)",
        "language": "en_GB",
        "path": "en/en_GB/alan/medium/en_GB-alan-medium",
    },
    {
        "voiceId": "en_GB-alba-medium",
        "name": "Alba (UK English — Natural Female)",
        "language": "en_GB",
        "path": "en/en_GB/alba/medium/en_GB-alba-medium",
    },
]

_CATALOG_BY_ID = {entry["voiceId"]: entry for entry in CATALOG}

try:
    from piper.voice import PiperVoice  # type: ignore[import-not-found]
except ImportError:
    PiperVoice = None  # type: ignore[assignment]


class RadioTtsEngine:
    """Lightweight CPU in-house TTS engine using Piper VITS ONNX voice models."""

    def __init__(self, models_dir: Path) -> None:
        self.models_dir = models_dir / "tts"
        self._voices: dict[str, Any] = {}
        self._last_used_at: float = 0.0
        self._lock = asyncio.Lock()

    @property
    def status(self) -> dict[str, Any]:
        return {
            "piperAvailable": PiperVoice is not None,
            "loadedVoices": list(self._voices.keys()),
        }

    def list_voices(self) -> list[dict[str, Any]]:
        result = []
        for entry in CATALOG:
            vid = entry["voiceId"]
            onnx_path = self.models_dir / f"{vid}.onnx"
            result.append({
                "voiceId": vid,
                "name": entry["name"],
                "language": entry["language"],
                "downloaded": onnx_path.exists(),
            })
        return result

    def unload_if_idle(self) -> bool:
        if self._voices and (time.monotonic() - self._last_used_at) > _IDLE_UNLOAD_SECONDS:
            self._voices.clear()
            logger.info("Unloaded idle Piper TTS voices to free memory.")
            return True
        return False

    async def synthesize_wav(self, text: str, voice_id: str, allow_downloads: bool = True) -> bytes:
        if PiperVoice is None:
            raise RuntimeError("piper-tts is not installed in flixer-ai.")
        clean_text = " ".join(text.strip().split())
        if not clean_text:
            raise ValueError("Text cannot be empty.")

        resolved_id = voice_id if voice_id in _CATALOG_BY_ID else CATALOG[0]["voiceId"]
        async with self._lock:
            voice = await asyncio.to_thread(self._ensure_voice, resolved_id, allow_downloads)
            wav_bytes = await asyncio.to_thread(self._render_wav, voice, clean_text)
            self._last_used_at = time.monotonic()
            return wav_bytes

    def _ensure_voice(self, voice_id: str, allow_downloads: bool) -> Any:
        if voice_id in self._voices:
            return self._voices[voice_id]

        entry = _CATALOG_BY_ID[voice_id]
        onnx_path = self.models_dir / f"{voice_id}.onnx"
        json_path = self.models_dir / f"{voice_id}.onnx.json"

        if not (onnx_path.exists() and json_path.exists()):
            if not allow_downloads:
                raise RuntimeError(f"Voice model {voice_id} is not downloaded and downloads are disabled.")
            self.models_dir.mkdir(parents=True, exist_ok=True)
            rel_path = entry["path"]
            for suffix, dest in ((".onnx", onnx_path), (".onnx.json", json_path)):
                url = f"{_VOICE_BASE_URL}/{rel_path}{suffix}"
                logger.info("Downloading lightweight Piper voice %s%s...", voice_id, suffix)
                tmp = dest.with_suffix(dest.suffix + ".tmp")
                with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
                    resp.raise_for_status()
                    with tmp.open("wb") as handle:
                        for chunk in resp.iter_bytes():
                            handle.write(chunk)
                tmp.replace(dest)

        voice = PiperVoice.load(str(onnx_path), config_path=str(json_path))
        self._voices[voice_id] = voice
        return voice

    @staticmethod
    def _render_wav(voice: Any, text: str) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_file:
            voice.synthesize_wav(text, wav_file)
        return buf.getvalue()
