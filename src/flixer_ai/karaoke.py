from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from .flixer_client import FlixerClient

logger = logging.getLogger("flixer_ai.karaoke")

_SAFE_ITEM_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")

CHUNK_DURATION_SECONDS = 10.0
CHUNK_PAD_SECONDS = 1.0

STEM_MEDIA_TYPES: dict[str, str] = {
    "opus": "audio/ogg; codecs=opus",
    "m4a": "audio/mp4",
    "mp3": "audio/mpeg",
}

STEM_FFMPEG_CODECS: dict[str, list[str]] = {
    "opus": ["-c:a", "libopus", "-b:a", "192k", "-vbr", "on"],
    "m4a": ["-c:a", "aac", "-b:a", "192k"],
    "mp3": ["-c:a", "libmp3lame", "-b:a", "256k"],
}


def validate_item_id(item_id: str) -> str:
    cleaned = item_id.strip()
    if not _SAFE_ITEM_ID.fullmatch(cleaned):
        raise ValueError("Invalid track identifier.")
    return cleaned


@dataclass(slots=True)
class KaraokeJob:
    item_id: str
    status: Literal["idle", "processing", "ready", "failed"] = "idle"
    progress: int = 0
    error: str | None = None
    model: str | None = None
    total_chunks: int | None = None
    duration_seconds: float | None = None
    chunks_ready: set[int] = field(default_factory=set)
    priority_chunk: int | None = None
    cancelled: bool = False
    task: asyncio.Task[None] | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "itemId": self.item_id,
            "status": self.status,
            "progress": self.progress,
            "error": self.error,
            "model": self.model,
            "chunksReady": sorted(self.chunks_ready) if self.chunks_ready else [],
            "totalChunks": self.total_chunks,
            "chunkDurationSeconds": CHUNK_DURATION_SECONDS,
            "durationSeconds": self.duration_seconds,
        }


class KaraokeManager:
    """Manages on-demand 2-stem vocal/instrumental separation and LRU stem caching."""

    def __init__(
        self,
        karaoke_dir: Path,
        models_dir: Path,
        *,
        enabled: bool = True,
        model_name: str = "UVR-MDX-NET-Inst_HQ_3.onnx",
        cache_max_bytes: int = 10 * 1024 * 1024 * 1024,
        stem_format: str = "opus",
        allow_downloads: bool = True,
    ) -> None:
        self.karaoke_dir = karaoke_dir
        self.models_dir = models_dir / "karaoke"
        self.enabled = enabled
        self.model_name = model_name
        self.cache_max_bytes = max(100 * 1024 * 1024, cache_max_bytes)
        self.stem_format = stem_format if stem_format in STEM_MEDIA_TYPES else "opus"
        self.allow_downloads = allow_downloads
        self._jobs: dict[str, KaraokeJob] = {}
        self._subscribers: dict[str, set[asyncio.Queue[dict[str, object]]]] = {}
        self._semaphore = asyncio.Semaphore(1)
        self._separator: object | None = None
        self._separator_model: str | None = None

    def _notify(self, item_id: str, payload: dict[str, object]) -> None:
        queues = self._subscribers.get(item_id)
        if not queues:
            return
        for queue in list(queues):
            try:
                queue.put_nowait(payload)
            except asyncio.QueueFull:
                pass

    @contextlib.asynccontextmanager
    async def subscribe(self, item_id: str) -> AsyncIterator[asyncio.Queue[dict[str, object]]]:
        clean_id = validate_item_id(item_id)
        queue: asyncio.Queue[dict[str, object]] = asyncio.Queue(maxsize=64)
        self._subscribers.setdefault(clean_id, set()).add(queue)
        try:
            yield queue
        finally:
            subs = self._subscribers.get(clean_id)
            if subs is not None:
                subs.discard(queue)
                if not subs:
                    self._subscribers.pop(clean_id, None)

    def configure(
        self,
        *,
        enabled: bool,
        model_name: str,
        cache_max_bytes: int,
        allow_downloads: bool,
        stem_format: str | None = None,
    ) -> None:
        self.enabled = enabled
        if model_name and model_name != self.model_name:
            self.model_name = model_name
            self._separator = None
            self._separator_model = None
        if stem_format and stem_format in STEM_FFMPEG_CODECS:
            self.stem_format = stem_format
        self.cache_max_bytes = max(100 * 1024 * 1024, cache_max_bytes)
        self.allow_downloads = allow_downloads

    def _track_dir(self, item_id: str) -> Path:
        return self.karaoke_dir / validate_item_id(item_id)

    def _stem_file(self, item_id: str, stem: str) -> Path:
        if stem not in {"vocals", "instrumental"}:
            raise ValueError("Stem must be 'vocals' or 'instrumental'.")
        return self._track_dir(item_id) / f"{stem}.{self.stem_format}"

    def _has_cached_stems(self, item_id: str) -> bool:
        vocals = self._stem_file(item_id, "vocals")
        inst = self._stem_file(item_id, "instrumental")
        return vocals.is_file() and inst.is_file()

    def _touch_track(self, item_id: str) -> None:
        meta_path = self._track_dir(item_id) / "meta.json"
        if not meta_path.is_file():
            return
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data["lastAccessedAt"] = time.time()
                meta_path.write_text(json.dumps(data), encoding="utf-8")
        except (OSError, ValueError):
            pass

    def get_status(self, item_id: str) -> dict[str, object]:
        clean_id = validate_item_id(item_id)
        if self._has_cached_stems(clean_id):
            self._touch_track(clean_id)
            return KaraokeJob(item_id=clean_id, status="ready", progress=100, model=self.model_name).to_dict()
        job = self._jobs.get(clean_id)
        if job is not None:
            return job.to_dict()
        return KaraokeJob(item_id=clean_id, status="idle", progress=0).to_dict()

    async def prepare(
        self,
        item_id: str,
        client: FlixerClient,
        *,
        start_seconds: float = 0.0,
    ) -> dict[str, object]:
        if not self.enabled:
            raise RuntimeError("Karaoke vocal separation is disabled.")
        clean_id = validate_item_id(item_id)
        if self._has_cached_stems(clean_id):
            self._touch_track(clean_id)
            return KaraokeJob(item_id=clean_id, status="ready", progress=100, model=self.model_name).to_dict()

        existing = self._jobs.get(clean_id)
        if existing is not None and existing.status == "processing" and existing.task and not existing.task.done():
            if start_seconds > 0:
                self.prioritize_seek(clean_id, start_seconds)
            return existing.to_dict()

        for other_id, other_job in self._jobs.items():
            if other_id != clean_id and other_job.status == "processing":
                other_job.cancelled = True

        job = KaraokeJob(item_id=clean_id, status="processing", progress=5, model=self.model_name)
        self._jobs[clean_id] = job
        self._notify(clean_id, {"type": "status", **job.to_dict()})
        job.task = asyncio.create_task(self._run_job(job, client, start_seconds))
        return job.to_dict()

    def prioritize_seek(self, item_id: str, seconds: float) -> None:
        clean_id = validate_item_id(item_id)
        job = self._jobs.get(clean_id)
        if job is None or job.status != "processing":
            return
        idx = max(0, int(seconds // CHUNK_DURATION_SECONDS))
        if job.total_chunks is not None:
            idx = min(idx, max(0, job.total_chunks - 1))
        job.priority_chunk = idx

    def _chunk_file(self, item_id: str, chunk_index: int, stem: str) -> Path:
        if stem not in {"vocals", "instrumental"}:
            raise ValueError("Stem must be 'vocals' or 'instrumental'.")
        if chunk_index < 0:
            raise ValueError("Invalid chunk index.")
        return self._track_dir(item_id) / "chunks" / str(chunk_index) / f"{stem}.mp3"

    def chunk_path(self, item_id: str, chunk_index: int, stem: str) -> tuple[Path, str]:
        clean_id = validate_item_id(item_id)
        path = self._chunk_file(clean_id, chunk_index, stem)
        if not path.is_file():
            raise FileNotFoundError(f"Chunk {chunk_index} stem '{stem}' not found for track {clean_id}.")
        return path, "audio/mpeg"

    async def _run_job(self, job: KaraokeJob, client: FlixerClient, start_seconds: float = 0.0) -> None:
        def set_progress(progress: int) -> None:
            clamped = max(0, min(100, progress))
            if clamped != job.progress:
                job.progress = clamped
                self._notify(job.item_id, {"type": "status", **job.to_dict()})

        async with self._semaphore:
            if self._has_cached_stems(job.item_id):
                job.status = "ready"
                job.progress = 100
                self._notify(job.item_id, {"type": "status", **job.to_dict()})
                return
            try:
                self.karaoke_dir.mkdir(parents=True, exist_ok=True)
                self.models_dir.mkdir(parents=True, exist_ok=True)
                target_dir = self._track_dir(job.item_id)
                chunks_root = target_dir / "chunks"
                chunks_root.mkdir(parents=True, exist_ok=True)

                with tempfile.TemporaryDirectory(prefix=f"karaoke-{job.item_id}-") as tmp:
                    tmp_path = Path(tmp)
                    source_path = tmp_path / "source_audio"
                    set_progress(10)
                    await client.download_track_audio(job.item_id, source_path)

                    duration = await asyncio.to_thread(self._probe_duration, source_path)
                    if duration is None or duration <= 0:
                        # Fallback to full-file separation if duration cannot be probed.
                        await self._run_full_fallback(job, source_path, tmp_path, target_dir, set_progress)
                        return

                    total_chunks = max(1, math.ceil(duration / CHUNK_DURATION_SECONDS))
                    job.duration_seconds = duration
                    job.total_chunks = total_chunks
                    start_idx = min(max(0, int(start_seconds // CHUNK_DURATION_SECONDS)), total_chunks - 1)
                    set_progress(15)

                    def pick_next_chunk() -> int | None:
                        if job.priority_chunk is not None:
                            p = min(max(0, job.priority_chunk), total_chunks - 1)
                            job.priority_chunk = None
                            for offset in range(total_chunks):
                                cand = (p + offset) % total_chunks
                                if cand not in job.chunks_ready:
                                    return cand
                        for offset in range(total_chunks):
                            cand = (start_idx + offset) % total_chunks
                            if cand not in job.chunks_ready:
                                return cand
                        return None

                    while (idx := pick_next_chunk()) is not None:
                        if job.cancelled:
                            shutil.rmtree(chunks_root, ignore_errors=True)
                            self._jobs.pop(job.item_id, None)
                            logger.info("Karaoke separation preempted for track %s", job.item_id)
                            return
                        chunk_start = idx * CHUNK_DURATION_SECONDS
                        chunk_dur = min(CHUNK_DURATION_SECONDS, max(0.1, duration - chunk_start))
                        pad_left = min(CHUNK_PAD_SECONDS, chunk_start)
                        pad_right = min(CHUNK_PAD_SECONDS, max(0.0, duration - (chunk_start + chunk_dur)))
                        extract_start = chunk_start - pad_left
                        extract_dur = pad_left + chunk_dur + pad_right

                        chunk_work = tmp_path / f"chunk_{idx}"
                        chunk_work.mkdir(parents=True, exist_ok=True)
                        chunk_wav = chunk_work / "input.wav"
                        await asyncio.to_thread(self._extract_chunk_wav, source_path, extract_start, extract_dur, chunk_wav)

                        vocals_wav, inst_wav = await asyncio.to_thread(
                            self._separate_to_wavs, chunk_wav, chunk_work / "stems"
                        )

                        chunk_out_dir = chunks_root / str(idx)
                        chunk_out_dir.mkdir(parents=True, exist_ok=True)
                        vocals_mp3 = chunk_out_dir / "vocals.mp3"
                        inst_mp3 = chunk_out_dir / "instrumental.mp3"
                        await asyncio.to_thread(self._trim_and_encode_mp3, vocals_wav, pad_left, chunk_dur, vocals_mp3)
                        await asyncio.to_thread(self._trim_and_encode_mp3, inst_wav, pad_left, chunk_dur, inst_mp3)
                        shutil.rmtree(chunk_work, ignore_errors=True)

                        job.chunks_ready.add(idx)
                        job.progress = 15 + int((len(job.chunks_ready) / total_chunks) * 75)
                        self._notify(
                            job.item_id,
                            {
                                "type": "chunk",
                                "itemId": job.item_id,
                                "status": "processing",
                                "chunkIndex": idx,
                                "startSeconds": chunk_start,
                                "durationSeconds": chunk_dur,
                                "totalChunks": total_chunks,
                                "chunksReady": sorted(job.chunks_ready),
                                "progress": job.progress,
                            },
                        )

                    set_progress(92)
                    out_dir = tmp_path / "encoded"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    vocals_out = out_dir / f"vocals.{self.stem_format}"
                    inst_out = out_dir / f"instrumental.{self.stem_format}"
                    await asyncio.to_thread(self._concat_chunks, chunks_root, total_chunks, "vocals", vocals_out)
                    await asyncio.to_thread(self._concat_chunks, chunks_root, total_chunks, "instrumental", inst_out)
                    shutil.move(str(vocals_out), str(target_dir / vocals_out.name))
                    shutil.move(str(inst_out), str(target_dir / inst_out.name))
                    shutil.rmtree(chunks_root, ignore_errors=True)

                    total_bytes = sum(
                        p.stat().st_size for p in target_dir.iterdir() if p.is_file()
                    )
                    now = time.time()
                    (target_dir / "meta.json").write_text(
                        json.dumps(
                            {
                                "itemId": job.item_id,
                                "model": self.model_name,
                                "format": self.stem_format,
                                "sizeBytes": total_bytes,
                                "createdAt": now,
                                "lastAccessedAt": now,
                            }
                        ),
                        encoding="utf-8",
                    )

                    await asyncio.to_thread(self._enforce_cache_quota)
                    job.progress = 100
                    job.status = "ready"
                    job.error = None
                    self._notify(job.item_id, {"type": "status", **job.to_dict()})
                    logger.info("Karaoke stems ready for track %s (%d bytes)", job.item_id, total_bytes)
            except Exception as error:
                logger.warning("Karaoke separation failed for track %s: %s", job.item_id, error)
                job.status = "failed"
                job.error = str(error)
                self._notify(job.item_id, {"type": "status", **job.to_dict()})

    async def _run_full_fallback(
        self,
        job: KaraokeJob,
        source_path: Path,
        tmp_path: Path,
        target_dir: Path,
        set_progress: object,
    ) -> None:
        loop = asyncio.get_running_loop()

        def on_separation_fraction(fraction: float) -> None:
            mapped = 35 + int(max(0.0, min(1.0, fraction)) * 45)
            loop.call_soon_threadsafe(set_progress, mapped)  # type: ignore[arg-type]

        set_progress(35)  # type: ignore[operator]
        vocals_wav, inst_wav = await asyncio.to_thread(
            self._separate_to_wavs, source_path, tmp_path / "stems", on_separation_fraction
        )
        set_progress(80)  # type: ignore[operator]
        out_dir = tmp_path / "encoded"
        out_dir.mkdir(parents=True, exist_ok=True)
        vocals_out = out_dir / f"vocals.{self.stem_format}"
        inst_out = out_dir / f"instrumental.{self.stem_format}"
        await asyncio.to_thread(self._encode_stem, vocals_wav, vocals_out)
        set_progress(90)  # type: ignore[operator]
        await asyncio.to_thread(self._encode_stem, inst_wav, inst_out)
        shutil.move(str(vocals_out), str(target_dir / vocals_out.name))
        shutil.move(str(inst_out), str(target_dir / inst_out.name))
        total_bytes = sum(p.stat().st_size for p in target_dir.iterdir() if p.is_file())
        now = time.time()
        (target_dir / "meta.json").write_text(
            json.dumps({
                "itemId": job.item_id,
                "model": self.model_name,
                "format": self.stem_format,
                "sizeBytes": total_bytes,
                "createdAt": now,
                "lastAccessedAt": now,
            }),
            encoding="utf-8",
        )
        await asyncio.to_thread(self._enforce_cache_quota)
        job.progress = 100
        job.status = "ready"
        job.error = None
        self._notify(job.item_id, {"type": "status", **job.to_dict()})

    def _probe_duration(self, source_path: Path) -> float | None:
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(source_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            return None
        try:
            value = float(result.stdout.strip())
            return value if math.isfinite(value) and value > 0 else None
        except ValueError:
            return None

    def _extract_chunk_wav(self, source_path: Path, start: float, duration: float, dest_wav: Path) -> None:
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            str(source_path),
            "-vn",
            "-ar",
            "44100",
            "-ac",
            "2",
            str(dest_wav),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0 or not dest_wav.is_file():
            raise RuntimeError(f"ffmpeg chunk extract failed: {result.stderr.strip() or 'unknown error'}")

    def _trim_and_encode_mp3(self, wav_path: Path, trim_start: float, duration: float, dest_mp3: Path) -> None:
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{trim_start:.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            str(wav_path),
            "-vn",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "libmp3lame",
            "-b:a",
            "192k",
            str(dest_mp3),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0 or not dest_mp3.is_file():
            raise RuntimeError(f"ffmpeg chunk encode failed: {result.stderr.strip() or 'unknown error'}")

    def _concat_chunks(self, chunks_root: Path, total_chunks: int, stem: str, dest_path: Path) -> None:
        list_file = chunks_root / f"concat_{stem}.txt"
        lines = [f"file '{(chunks_root / str(i) / f'{stem}.mp3').as_posix()}'" for i in range(total_chunks)]
        list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        codec_args = STEM_FFMPEG_CODECS[self.stem_format]
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_file),
            "-vn",
            "-ar",
            "48000",
            "-ac",
            "2",
            *codec_args,
            str(dest_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0 or not dest_path.is_file():
            raise RuntimeError(f"ffmpeg stem concat failed: {result.stderr.strip() or 'unknown error'}")

    def _get_separator(self, output_dir: Path) -> object:
        try:
            from audio_separator.separator import Separator  # type: ignore[import-not-found]
        except ImportError as error:
            raise RuntimeError(
                "audio-separator is not installed in this flixer-ai environment."
            ) from error

        if self._separator is None or self._separator_model != self.model_name:
            sep = Separator(
                model_file_dir=str(self.models_dir),
                output_dir=str(output_dir),
                output_format="WAV",
            )
            sep.load_model(model_filename=self.model_name)
            self._separator = sep
            self._separator_model = self.model_name
        else:
            self._separator.output_dir = str(output_dir)  # type: ignore[attr-defined]
            model_inst = getattr(self._separator, "model_instance", None)
            if model_inst is not None:
                model_inst.output_dir = str(output_dir)
        return self._separator

    def _separate_to_wavs(
        self,
        source_path: Path,
        output_dir: Path,
        on_progress: object | None = None,
    ) -> tuple[Path, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        separator = self._get_separator(output_dir)

        orig_update = None
        tqdm_cls = None
        if callable(on_progress):
            try:
                from tqdm import tqdm as tqdm_cls  # type: ignore[import-not-found]
                orig_update = tqdm_cls.update

                def wrapped_update(bar_self, n=1):  # type: ignore[no-untyped-def]
                    res = orig_update(bar_self, n)
                    total = getattr(bar_self, "total", None)
                    current = getattr(bar_self, "n", 0)
                    if total and total > 0:
                        on_progress(current / total)
                    return res

                tqdm_cls.update = wrapped_update  # type: ignore[method-assign]
            except ImportError:
                tqdm_cls = None

        try:
            output_files = separator.separate(str(source_path))  # type: ignore[attr-defined]
        finally:
            if tqdm_cls is not None and orig_update is not None:
                tqdm_cls.update = orig_update  # type: ignore[method-assign]

        vocals_path: Path | None = None
        inst_path: Path | None = None
        for file_entry in output_files:
            candidate = Path(file_entry)
            if not candidate.is_absolute():
                candidate = output_dir / candidate
            lower_name = candidate.name.lower()
            if "vocal" in lower_name and vocals_path is None:
                vocals_path = candidate
            elif ("inst" in lower_name or "no_vocal" in lower_name or "accompaniment" in lower_name) and inst_path is None:
                inst_path = candidate
        if vocals_path is None or inst_path is None or not vocals_path.is_file() or not inst_path.is_file():
            raise RuntimeError("Separator did not produce both vocal and instrumental stems.")
        return vocals_path, inst_path

    def _encode_stem(self, wav_path: Path, dest_path: Path) -> None:
        codec_args = STEM_FFMPEG_CODECS[self.stem_format]
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(wav_path),
            "-vn",
            "-ar",
            "48000",
            "-ac",
            "2",
            *codec_args,
            str(dest_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode != 0 or not dest_path.is_file():
            raise RuntimeError(f"ffmpeg stem encoding failed: {result.stderr.strip() or 'unknown error'}")

    def _enforce_cache_quota(self) -> None:
        if not self.karaoke_dir.is_dir():
            return
        entries: list[tuple[float, int, Path]] = []
        total_bytes = 0
        for track_dir in self.karaoke_dir.iterdir():
            if not track_dir.is_dir():
                continue
            size = sum(f.stat().st_size for f in track_dir.iterdir() if f.is_file())
            total_bytes += size
            last_access = track_dir.stat().st_mtime
            meta_file = track_dir / "meta.json"
            if meta_file.is_file():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                    if isinstance(meta, dict) and isinstance(meta.get("lastAccessedAt"), (int, float)):
                        last_access = float(meta["lastAccessedAt"])
                except (OSError, ValueError):
                    pass
            entries.append((last_access, size, track_dir))

        if total_bytes <= self.cache_max_bytes:
            return

        entries.sort(key=lambda item: item[0])
        for _, size, track_dir in entries:
            if total_bytes <= self.cache_max_bytes:
                break
            shutil.rmtree(track_dir, ignore_errors=True)
            total_bytes = max(0, total_bytes - size)
            self._jobs.pop(track_dir.name, None)

    def stem_path(self, item_id: str, stem: str) -> tuple[Path, str]:
        clean_id = validate_item_id(item_id)
        path = self._stem_file(clean_id, stem)
        if not path.is_file():
            raise FileNotFoundError(f"Stem '{stem}' not found for track {clean_id}.")
        self._touch_track(clean_id)
        return path, STEM_MEDIA_TYPES[self.stem_format]

    def clear_cache(self) -> int:
        if not self.karaoke_dir.is_dir():
            return 0
        removed = 0
        active = {job_id for job_id, job in self._jobs.items() if job.status == "processing"}
        for track_dir in list(self.karaoke_dir.iterdir()):
            if not track_dir.is_dir() or track_dir.name in active:
                continue
            shutil.rmtree(track_dir, ignore_errors=True)
            self._jobs.pop(track_dir.name, None)
            removed += 1
        return removed

    @property
    def status(self) -> dict[str, object]:
        cache_bytes = 0
        cached_tracks = 0
        if self.karaoke_dir.is_dir():
            for track_dir in self.karaoke_dir.iterdir():
                if not track_dir.is_dir():
                    continue
                cached_tracks += 1
                cache_bytes += sum(f.stat().st_size for f in track_dir.iterdir() if f.is_file())
        active_jobs = sum(1 for job in self._jobs.values() if job.status == "processing")
        return {
            "enabled": self.enabled,
            "model": self.model_name,
            "modelLoaded": self._separator is not None,
            "stemFormat": self.stem_format,
            "cacheMaxBytes": self.cache_max_bytes,
            "cacheBytes": cache_bytes,
            "cachedTracks": cached_tracks,
            "activeJobs": active_jobs,
        }
