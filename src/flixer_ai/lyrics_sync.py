from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import difflib
import logging
import os
import re
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable, Literal

if TYPE_CHECKING:
    from .karaoke import KaraokeManager

logger = logging.getLogger(__name__)

LRC_LINE_TAG_RE = re.compile(r"^(?:\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\])+")
LRC_META_TAG_RE = re.compile(r"^\[(ti|ar|al|au|by|offset|length|re|ve):.*\]$", re.IGNORECASE)
WORD_TAG_RE = re.compile(r"<\d{1,3}:\d{2}(?:[.:]\d{1,3})?>")
NORM_WORD_RE = re.compile(r"[^\w']+", re.UNICODE)


def is_section_header(text: str) -> bool:
    t = text.strip()
    return t.startswith("[") and t.endswith("]") and not bool(re.match(r"^\[\d", t))


def format_mmss(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    return f"{s // 60:02d}:{s % 60:02d}"


def format_lrc_ms(ms: int) -> str:
    clamped = max(0, int(round(ms)))
    total_centis = round(clamped / 10)
    mins = total_centis // 6000
    secs = (total_centis % 6000) // 100
    centis = total_centis % 100
    return f"{mins:02d}:{secs:02d}.{centis:02d}"


def strip_lrc_tags(line: str) -> str:
    without_line = LRC_LINE_TAG_RE.sub("", line.strip())
    return WORD_TAG_RE.sub("", without_line).strip()


def _norm_word(word: str) -> str:
    normalized = (
        word.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u02bc", "'")
        .replace("\u2032", "'")
    )
    return NORM_WORD_RE.sub("", normalized).lower()


def prepare_lines(raw_lyrics: str) -> list[dict[str, Any]]:
    prepared: list[dict[str, Any]] = []
    for raw in raw_lyrics.replace("\r\n", "\n").split("\n"):
        trimmed = raw.strip()
        if LRC_META_TAG_RE.match(trimmed):
            continue
        clean = strip_lrc_tags(trimmed)
        if not clean:
            prepared.append({"text": "", "syncable": False, "words": []})
        elif is_section_header(clean):
            prepared.append({"text": clean, "syncable": False, "words": []})
        else:
            words = [w for w in clean.split() if w]
            prepared.append({"text": clean, "syncable": len(words) > 0, "words": words})
    while prepared and not prepared[-1]["text"]:
        prepared.pop()
    return prepared


def _next_syncable_start(lines: list[dict[str, Any]], index: int) -> int | None:
    for candidate in lines[index + 1 :]:
        if candidate.get("syncable") and candidate.get("timeMs") is not None:
            return int(candidate["timeMs"])
    return None


def serialize_aligned_lines(lines: list[dict[str, Any]], mode: Literal["line", "word"]) -> str:
    out: list[str] = []
    for idx, line in enumerate(lines):
        if not line.get("syncable"):
            out.append(line.get("text", ""))
            continue
        time_ms = line.get("timeMs")
        end_ms = line.get("endMs")
        next_start = _next_syncable_start(lines, idx)
        emit_end = end_ms is not None and (next_start is None or end_ms + 300 < next_start)
        words = line.get("words") or []
        if mode == "word" and any(w.get("timeMs") is not None for w in words):
            first_word_ms = next((w["timeMs"] for w in words if w.get("timeMs") is not None), None)
            line_start = time_ms if time_ms is not None else first_word_ms
            body = " ".join(
                f"<{format_lrc_ms(w['timeMs'])}>{w['text']}" if w.get("timeMs") is not None else w["text"]
                for w in words
            ).strip()
            if line_start is not None:
                out.append(f"[{format_lrc_ms(line_start)}]{body}")
                if emit_end and end_ms is not None and end_ms > line_start:
                    out.append(f"[{format_lrc_ms(end_ms)}]")
            else:
                out.append(line.get("text", ""))
        elif time_ms is not None:
            out.append(f"[{format_lrc_ms(time_ms)}]{line.get('text', '')}")
            if emit_end and end_ms is not None and end_ms > time_ms:
                out.append(f"[{format_lrc_ms(end_ms)}]")
        else:
            out.append(line.get("text", ""))
    return "\n".join(out).strip()


def map_aligned_words_to_lines(
    prepared: list[dict[str, Any]],
    aligned_words: list[tuple[str, int, int, float | None]],
) -> list[dict[str, Any]]:
    """Maps flat aligned (word, start_ms, end_ms, confidence) tuples back onto original prepared lines."""
    cursor = 0
    total_aligned = len(aligned_words)
    result: list[dict[str, Any]] = []

    for entry in prepared:
        if not entry["syncable"]:
            result.append({
                "text": entry["text"],
                "timeMs": None,
                "endMs": None,
                "words": [],
            })
            continue

        orig_words: list[str] = entry["words"]
        mapped_words: list[dict[str, Any]] = []
        for w in orig_words:
            if cursor < total_aligned:
                _, start_ms, end_ms, conf = aligned_words[cursor]
                cursor += 1
                mapped_words.append({
                    "text": w,
                    "timeMs": max(0, int(start_ms)),
                    "_endMs": max(0, int(end_ms)),
                    "confidence": conf,
                    "alternatives": [],
                })
            else:
                mapped_words.append({
                    "text": w,
                    "timeMs": None,
                    "_endMs": None,
                    "confidence": None,
                    "alternatives": [],
                })

        stamped = [mw for mw in mapped_words if mw["timeMs"] is not None]
        line_start = stamped[0]["timeMs"] if stamped else None
        line_end = stamped[-1]["_endMs"] if stamped else None
        clean_words = [
            {
                "text": mw["text"],
                "timeMs": mw["timeMs"],
                "confidence": mw["confidence"],
                "alternatives": mw["alternatives"],
            }
            for mw in mapped_words
        ]
        result.append({
            "text": entry["text"],
            "timeMs": line_start,
            "endMs": line_end,
            "words": clean_words,
        })

    return result


def annotate_word_possibilities(
    mapped_lines: list[dict[str, Any]],
    transcribed_words: list[str],
) -> None:
    """Compares existing lyric words against Whisper's heard words and attaches alternatives where they differ."""
    flat_refs: list[dict[str, Any]] = []
    for line in mapped_lines:
        for w in line.get("words") or []:
            flat_refs.append(w)

    if not flat_refs or not transcribed_words:
        return

    orig_norm = [_norm_word(w["text"]) for w in flat_refs]
    ai_norm = [_norm_word(w) for w in transcribed_words]

    matcher = difflib.SequenceMatcher(None, orig_norm, ai_norm, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "replace":
            continue
        orig_len = i2 - i1
        ai_len = j2 - j1
        if orig_len == ai_len:
            for offset in range(orig_len):
                ref = flat_refs[i1 + offset]
                ai_raw = transcribed_words[j1 + offset].strip()
                if ai_raw and _norm_word(ai_raw) and _norm_word(ai_raw) != _norm_word(ref["text"]):
                    ref["alternatives"] = [ref["text"], ai_raw]
        elif orig_len == 1 and ai_len > 1 and ai_len <= 3:
            ref = flat_refs[i1]
            ai_joined = " ".join(w.strip() for w in transcribed_words[j1:j2] if w.strip())
            if ai_joined and _norm_word(ai_joined) != _norm_word(ref["text"]):
                ref["alternatives"] = [ref["text"], ai_joined]


_LINE_BREAK_PUNCTUATION = (",", ".", "!", "?", ";", ":")


def split_transcribed_words_into_lines(
    words: list[dict[str, Any]],
    *,
    pause_gap_ms: int = 1200,
    max_words: int = 14,
) -> list[dict[str, Any]]:
    lines: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []

    def flush() -> None:
        if not current:
            return
        line_start = next((w["timeMs"] for w in current if w.get("timeMs") is not None), None)
        last_end = current[-1].get("_endMs")
        line_end = last_end if last_end is not None else current[-1].get("timeMs")
        clean_words = [
            {
                "text": w["text"],
                "timeMs": w["timeMs"],
                "confidence": w.get("confidence"),
                "alternatives": w.get("alternatives") or [],
            }
            for w in current
        ]
        lines.append({
            "text": " ".join(w["text"] for w in clean_words),
            "timeMs": line_start,
            "endMs": line_end,
            "words": clean_words,
            "syncable": True,
        })
        current.clear()

    for w in words:
        if current:
            prev_end = current[-1].get("_endMs")
            if prev_end is None:
                prev_end = current[-1].get("timeMs")
            cur_start = w.get("timeMs")
            gap_threshold = 400 if w.get("_segStart") else pause_gap_ms
            if prev_end is not None and cur_start is not None and (cur_start - prev_end) >= gap_threshold:
                flush()
        current.append(w)
        stripped = w["text"].rstrip("\"'”’)]")
        if stripped.endswith(_LINE_BREAK_PUNCTUATION) or len(current) >= max_words:
            flush()

    flush()
    return lines


class LyricsSyncService:
    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = (model_name or os.getenv("FLIXER_AI_LYRICS_MODEL") or "base").strip()
        self.enabled = True
        self.compute_type = "auto"
        self.idle_unload_seconds = 0
        self._lock = threading.Lock()
        self._model: Any = None
        self._fw_model: Any = None
        self._jobs: dict[str, dict[str, Any]] = {}
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._subscribers: dict[str, set[asyncio.Queue[dict[str, Any]]]] = {}
        self._loop: asyncio.AbstractEventLoop | None = None

    @asynccontextmanager
    async def subscribe(self, item_id: str) -> AsyncIterator[asyncio.Queue[dict[str, Any]]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=64)
        subs = self._subscribers.setdefault(item_id, set())
        subs.add(queue)
        try:
            yield queue
        finally:
            subs.discard(queue)
            if not subs:
                self._subscribers.pop(item_id, None)

    def _notify_subscribers(self, item_id: str, payload: dict[str, Any]) -> None:
        subs = list(self._subscribers.get(item_id, ()))
        if not subs:
            return
        loop = self._loop
        if loop is None or loop.is_closed():
            return

        def _deliver() -> None:
            for q in subs:
                try:
                    if q.full():
                        q.get_nowait()
                    q.put_nowait(payload)
                except Exception:
                    pass

        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            _deliver()
        else:
            loop.call_soon_threadsafe(_deliver)

    def configure(
        self,
        *,
        enabled: bool | None = None,
        model_name: str | None = None,
        compute_type: str | None = None,
        idle_unload_seconds: int | None = None,
    ) -> None:
        with self._lock:
            if enabled is not None:
                self.enabled = enabled
            if model_name and model_name != self.model_name:
                self.model_name = model_name
                self._model = None
                self._fw_model = None
            if compute_type in {"auto", "float16", "int8"} and compute_type != self.compute_type:
                self.compute_type = compute_type
                self._model = None
                self._fw_model = None
            if idle_unload_seconds is not None and idle_unload_seconds >= 0:
                self.idle_unload_seconds = idle_unload_seconds

    @property
    def status(self) -> dict[str, Any]:
        active_jobs = sum(1 for job in self._jobs.values() if job.get("status") == "processing")
        return {
            "enabled": self.enabled,
            "model": self.model_name,
            "computeType": self.compute_type,
            "idleUnloadSeconds": self.idle_unload_seconds,
            "modelLoaded": self._model is not None,
            "activeJobs": active_jobs,
        }

    def get_status(self, item_id: str) -> dict[str, Any]:
        job = self._jobs.get(item_id)
        if not job:
            return {
                "itemId": item_id,
                "status": "idle",
                "progress": 0,
                "stage": None,
                "error": None,
                "partialResult": None,
                "result": None,
            }
        return dict(job)

    def _update_job(
        self,
        item_id: str,
        *,
        status: Literal["idle", "processing", "ready", "failed"] | None = None,
        progress: int | None = None,
        stage: str | None = None,
        error: str | None = None,
        partial_result: dict[str, Any] | None = None,
        result: dict[str, Any] | None = None,
    ) -> None:
        job = self._jobs.setdefault(
            item_id,
            {"itemId": item_id, "status": "processing", "progress": 0, "stage": "", "error": None, "partialResult": None, "result": None},
        )
        if status is not None:
            job["status"] = status
        if progress is not None:
            job["progress"] = max(0, min(100, int(progress)))
        if stage is not None:
            job["stage"] = stage
        if error is not None:
            job["error"] = error
        if partial_result is not None:
            job["partialResult"] = partial_result
        if result is not None:
            job["result"] = result
        self._notify_subscribers(item_id, {"type": "status", **dict(job)})

    def _resolve_device(self) -> tuple[str, str]:
        override_ct = self.compute_type if self.compute_type in {"float16", "int8"} else None
        if os.getenv("FLIXER_AI_COMPUTE_MODE", "auto").strip().lower() == "cpu":
            return "cpu", "int8" if override_ct == "float16" or override_ct is None else override_ct
        try:
            import ctranslate2  # type: ignore[import-untyped]

            if ctranslate2.get_cuda_device_count() > 0:
                return "cuda", override_ct or "float16"
        except Exception:
            pass
        return "cpu", "int8"

    def _get_model(self) -> Any:
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                import stable_whisper  # type: ignore[import-untyped]
            except ImportError as exc:
                raise RuntimeError("stable-ts / faster-whisper is not installed in flixer-ai.") from exc
            device, compute_type = self._resolve_device()
            logger.info("Loading faster-whisper alignment model '%s' on %s (%s)...", self.model_name, device, compute_type)
            try:
                self._model = stable_whisper.load_faster_whisper(
                    self.model_name,
                    device=device,
                    compute_type=compute_type,
                )
            except Exception:
                if device == "cpu":
                    raise
                logger.warning("CUDA Whisper load failed; falling back to CPU (int8).", exc_info=True)
                self._model = stable_whisper.load_faster_whisper(
                    self.model_name,
                    device="cpu",
                    compute_type="int8",
                )
            return self._model

    def _get_faster_whisper_model(self) -> Any:
        with self._lock:
            if self._fw_model is not None:
                return self._fw_model
            try:
                from faster_whisper import WhisperModel  # type: ignore[import-untyped]
            except ImportError as exc:
                raise RuntimeError("faster-whisper is not installed in flixer-ai.") from exc
            device, compute_type = self._resolve_device()
            try:
                self._fw_model = WhisperModel(self.model_name, device=device, compute_type=compute_type)
            except Exception:
                if device == "cpu":
                    raise
                logger.warning("CUDA WhisperModel load failed; falling back to CPU (int8).", exc_info=True)
                self._fw_model = WhisperModel(self.model_name, device="cpu", compute_type="int8")
            return self._fw_model

    def _resolve_audio_source(
        self,
        item_id: str,
        audio_path: str,
        karaoke: KaraokeManager | None,
    ) -> tuple[Path, bool]:
        if karaoke is not None and item_id:
            try:
                vocals = karaoke._stem_file(item_id, "vocals")
                if vocals.is_file():
                    return vocals, True
            except Exception:
                pass
        source = Path(audio_path)
        if not source.is_file():
            raise ValueError(f"Audio file not found: {audio_path}")
        return source, False

    def _load_audio_16k(self, source: Path) -> Any:
        import librosa  # type: ignore[import-untyped]
        import numpy as np

        audio, _ = librosa.load(str(source), sr=16000, mono=True)
        return np.asarray(audio, dtype=np.float32)

    def _build_payload(
        self,
        aligned_lines: list[dict[str, Any]],
        mode: Literal["line", "word"],
        used_vocal_stem: bool,
    ) -> dict[str, Any]:
        lrc = serialize_aligned_lines(aligned_lines, mode)
        public_lines = [
            {
                "text": l["text"],
                "timeMs": l["timeMs"],
                "endMs": l["endMs"],
                "words": l["words"],
            }
            for l in aligned_lines
        ]
        return {
            "lrc": lrc,
            "mode": mode,
            "usedVocalStem": used_vocal_stem,
            "lines": public_lines,
        }

    def _run_alignment_sync(
        self,
        source: Path,
        raw_lyrics: str,
        mode: Literal["line", "word"],
        language: str | None,
        used_vocal_stem: bool,
        on_progress: Callable[[int, str, dict[str, Any] | None], None] | None = None,
    ) -> list[dict[str, Any]]:
        if on_progress:
            on_progress(10, "Decoding audio…", None)
        audio = self._load_audio_16k(source)
        total_seconds = max(0.01, float(len(audio)) / 16000.0) if hasattr(audio, "__len__") else 0.0

        prepared = prepare_lines(raw_lyrics)
        syncable_lines = [entry for entry in prepared if entry["syncable"]]

        if syncable_lines:
            if on_progress:
                on_progress(25, "Loading AI model…", None)
            model = self._get_model()
            plain_text = "\n".join(entry["text"] for entry in syncable_lines)
            if on_progress:
                on_progress(45, "Aligning lyrics to audio…", None)
            aligned = model.align(audio, plain_text, regroup=False, language=language or "en")
            flat_words: list[tuple[str, int, int, float | None]] = []
            for seg in getattr(aligned, "segments", []):
                for w in getattr(seg, "words", []):
                    word_txt = str(getattr(w, "word", "")).strip()
                    if not word_txt:
                        continue
                    start_ms = round(float(getattr(w, "start", 0.0)) * 1000)
                    end_ms = round(float(getattr(w, "end", 0.0)) * 1000)
                    prob_raw = getattr(w, "probability", None)
                    conf = round(float(prob_raw), 3) if prob_raw is not None else None
                    flat_words.append((word_txt, start_ms, end_ms, conf))
            mapped = map_aligned_words_to_lines(prepared, flat_words)
            for idx, entry in enumerate(prepared):
                mapped[idx]["syncable"] = entry["syncable"]

            if on_progress:
                on_progress(
                    75,
                    "Checking word possibilities…",
                    self._build_payload(mapped, mode, used_vocal_stem),
                )
            try:
                def _poss_progress(seek: float, total: float) -> None:
                    if on_progress and total > 0:
                        frac = max(0.0, min(1.0, seek / total))
                        on_progress(75 + round(frac * 20), f"Checking word possibilities ({format_mmss(seek)} / {format_mmss(total)})…", None)

                tx = model.transcribe(
                    audio,
                    word_timestamps=True,
                    initial_prompt=plain_text[:400],
                    language=language or "en",
                    beam_size=1,
                    progress_callback=_poss_progress,
                )
                ai_words: list[str] = []
                for seg in getattr(tx, "segments", []):
                    for w in getattr(seg, "words", []):
                        wt = str(getattr(w, "word", "")).strip()
                        if wt:
                            ai_words.append(wt)
                annotate_word_possibilities(mapped, ai_words)
            except Exception as exc:
                logger.warning("Word possibility transcription pass failed: %s", exc)

            return mapped

        if on_progress:
            on_progress(25, "Loading AI model…", None)
        fw_model = self._get_faster_whisper_model()
        if on_progress:
            on_progress(30, "Transcribing lyrics from audio…", None)

        tx_kwargs: dict[str, Any] = {"word_timestamps": True}
        if language:
            tx_kwargs["language"] = language
        segments_iter, info = fw_model.transcribe(audio, **tx_kwargs)
        dur = float(getattr(info, "duration", 0.0) or total_seconds or 0.0)
        all_words: list[dict[str, Any]] = []
        transcribed: list[dict[str, Any]] = []
        for seg in segments_iter:
            seg_text = str(getattr(seg, "text", "")).strip()
            if not seg_text:
                continue
            seg_words = [w for w in (getattr(seg, "words", None) or []) if str(getattr(w, "word", "")).strip()]
            seg_end = float(getattr(seg, "end", 0.0))
            seg_end_ms = max(0, round(seg_end * 1000))
            words_out: list[dict[str, Any]] = []
            for idx, w in enumerate(seg_words):
                wt = str(getattr(w, "word", "")).strip()
                prob_raw = getattr(w, "probability", None)
                start_ms = max(0, round(float(getattr(w, "start", 0.0)) * 1000))
                raw_end = getattr(w, "end", None)
                end_ms = max(start_ms, round(float(raw_end) * 1000)) if raw_end is not None else (max(start_ms, seg_end_ms) if idx == len(seg_words) - 1 else start_ms)
                words_out.append({
                    "text": wt,
                    "timeMs": start_ms,
                    "_endMs": end_ms,
                    "_segStart": idx == 0,
                    "confidence": round(float(prob_raw), 3) if prob_raw is not None else None,
                    "alternatives": [],
                })
            if not words_out:
                seg_start_ms = max(0, round(float(getattr(seg, "start", 0.0)) * 1000))
                words_out = [{"text": w, "timeMs": seg_start_ms, "_endMs": seg_end_ms, "_segStart": i == 0, "confidence": None, "alternatives": []} for i, w in enumerate(seg_text.split()) if w]
            all_words.extend(words_out)
            transcribed = split_transcribed_words_into_lines(all_words)
            if on_progress:
                pct = 30 + round(max(0.0, min(1.0, seg_end / dur)) * 65) if dur > 0 else 60
                stage_msg = f"Transcribing lyrics ({format_mmss(seg_end)} / {format_mmss(dur)})…" if dur > 0 else f"Transcribing lyrics ({len(transcribed)} lines)…"
                on_progress(pct, stage_msg, self._build_payload(transcribed, mode, used_vocal_stem))
        return transcribed

    async def auto_sync(
        self,
        item_id: str,
        audio_path: str,
        lyrics: str = "",
        mode: Literal["line", "word"] = "line",
        language: str | None = None,
        karaoke: KaraokeManager | None = None,
        on_progress: Callable[[int, str, dict[str, Any] | None], None] | None = None,
    ) -> dict[str, Any]:
        source, used_vocal_stem = self._resolve_audio_source(item_id, audio_path, karaoke)
        aligned_lines = await asyncio.to_thread(
            self._run_alignment_sync,
            source,
            lyrics,
            mode,
            language,
            used_vocal_stem,
            on_progress,
        )
        return self._build_payload(aligned_lines, mode, used_vocal_stem)

    async def start_auto_sync(
        self,
        item_id: str,
        audio_path: str,
        lyrics: str = "",
        mode: Literal["line", "word"] = "line",
        language: str | None = None,
        karaoke: KaraokeManager | None = None,
    ) -> dict[str, Any]:
        # Validate audio path synchronously before spawning background job
        self._resolve_audio_source(item_id, audio_path, karaoke)
        self._loop = asyncio.get_running_loop()

        prev = self._tasks.get(item_id)
        if prev and not prev.done():
            prev.cancel()

        self._jobs[item_id] = {
            "itemId": item_id,
            "status": "processing",
            "progress": 5,
            "stage": "Starting AI sync…",
            "error": None,
            "partialResult": None,
            "result": None,
        }

        def progress_cb(pct: int, msg: str, partial_result: dict[str, Any] | None = None) -> None:
            self._update_job(item_id, progress=pct, stage=msg, partial_result=partial_result)

        async def _runner() -> None:
            try:
                res = await self.auto_sync(
                    item_id=item_id,
                    audio_path=audio_path,
                    lyrics=lyrics,
                    mode=mode,
                    language=language,
                    karaoke=karaoke,
                    on_progress=progress_cb,
                )
                self._update_job(item_id, status="ready", progress=100, stage="Complete", result=res)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Auto-sync job failed for %s", item_id)
                self._update_job(item_id, status="failed", error=str(exc), stage="Failed")

        self._tasks[item_id] = asyncio.create_task(_runner())
        return self.get_status(item_id)
