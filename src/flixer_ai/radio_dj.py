from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from pathlib import Path
from typing import Any

import httpx

from .schemas import RadioDjScriptRequest, RadioDjScriptResponse, RadioTrackCandidate

logger = logging.getLogger("flixer_ai.radio_dj")

_DJ_MODEL_REPO = "bartowski/SmolLM2-360M-Instruct-GGUF"
_DJ_MODEL_FILE = "SmolLM2-360M-Instruct-Q4_K_M.gguf"
_DJ_IDLE_UNLOAD_SECONDS = 300.0

try:
    from llama_cpp import Llama  # type: ignore[import-not-found]
except ImportError:
    Llama = None  # type: ignore[assignment]


def _clean_phrase(text: str | None) -> str | None:
    if not text:
        return None
    cleaned = re.sub(r"[*_`#]+", "", text).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned or None


class RadioDjGenerator:
    """Generates composable, reusable DJ script phrases using a lightweight local LLM with template fallback."""

    def __init__(self, models_dir: Path, rng: random.Random | None = None) -> None:
        self.models_dir = models_dir / "dj"
        self._rng = rng or random.Random()
        self._llm: Any = None
        self._last_used_at: float = 0.0
        self.idle_unload_seconds: float = _DJ_IDLE_UNLOAD_SECONDS
        self._lock = asyncio.Lock()

    def configure(self, *, idle_unload_seconds: int | None = None) -> None:
        if idle_unload_seconds is not None and idle_unload_seconds >= 0:
            self.idle_unload_seconds = float(idle_unload_seconds)

    @property
    def status(self) -> dict[str, Any]:
        model_path = self.models_dir / _DJ_MODEL_FILE
        return {
            "llamaCppAvailable": Llama is not None,
            "modelFilePresent": model_path.exists(),
            "modelLoaded": self._llm is not None,
            "modelName": _DJ_MODEL_FILE if Llama is not None else "template-only",
            "idleUnloadSeconds": int(self.idle_unload_seconds),
        }

    def unload_if_idle(self) -> bool:
        if self.idle_unload_seconds > 0 and self._llm is not None and (time.monotonic() - self._last_used_at) > self.idle_unload_seconds:
            self._llm = None
            logger.info("Unloaded idle radio DJ LLM to free memory.")
            return True
        return False

    async def generate_script(self, req: RadioDjScriptRequest) -> RadioDjScriptResponse:
        if req.use_llm and Llama is not None:
            llm_result = await self._try_llm_script(req)
            if llm_result is not None:
                return llm_result
        return self._template_script(req)

    async def _try_llm_script(self, req: RadioDjScriptRequest) -> RadioDjScriptResponse | None:
        async with self._lock:
            try:
                llm = await asyncio.to_thread(self._ensure_llm, req.allow_downloads)
            except Exception as error:
                logger.warning("Failed to load radio DJ LLM, falling back to templates: %s", error)
                return None
            if llm is None:
                return None

            prompt = self._build_prompt(req)
            try:
                raw = await asyncio.to_thread(
                    self._infer_json,
                    llm,
                    prompt,
                    req.system_prompt,
                    req.temperature,
                    req.max_tokens,
                )
                self._last_used_at = time.monotonic()
            except Exception as error:
                logger.warning("Radio DJ LLM inference failed, falling back to templates: %s", error)
                return None

        parsed = self._parse_llm_output(raw, req)
        return parsed

    def download_model(self) -> dict[str, Any]:
        model_path = self.models_dir / _DJ_MODEL_FILE
        if not model_path.exists():
            self.models_dir.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/{_DJ_MODEL_REPO}/resolve/main/{_DJ_MODEL_FILE}"
            logger.info("Downloading lightweight radio DJ model %s...", _DJ_MODEL_FILE)
            tmp_path = model_path.with_suffix(".tmp")
            with httpx.stream("GET", url, follow_redirects=True, timeout=180.0) as resp:
                resp.raise_for_status()
                with tmp_path.open("wb") as handle:
                    for chunk in resp.iter_bytes():
                        handle.write(chunk)
            tmp_path.replace(model_path)
            logger.info("Downloaded lightweight radio DJ model %s.", _DJ_MODEL_FILE)
        return self.status

    def _ensure_llm(self, allow_downloads: bool) -> Any:
        if self._llm is not None:
            return self._llm
        if Llama is None:
            return None
        model_path = self.models_dir / _DJ_MODEL_FILE
        if not model_path.exists():
            if not allow_downloads:
                return None
            self.models_dir.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/{_DJ_MODEL_REPO}/resolve/main/{_DJ_MODEL_FILE}"
            logger.info("Downloading lightweight radio DJ model %s...", _DJ_MODEL_FILE)
            tmp_path = model_path.with_suffix(".tmp")
            with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
                resp.raise_for_status()
                with tmp_path.open("wb") as handle:
                    for chunk in resp.iter_bytes():
                        handle.write(chunk)
            tmp_path.replace(model_path)
        self._llm = Llama(model_path=str(model_path), n_ctx=1024, n_threads=2, verbose=False)
        self._last_used_at = time.monotonic()
        return self._llm

    _DEFAULT_SYSTEM_PROMPT = (
        "You are an experienced, natural radio DJ broadcasting on Flixer Radio. "
        "Write a short, conversational, authentic spoken link connecting the previous track to the upcoming track (15-30 seconds when spoken). "
        "Sound warm, confident, and effortless — never scripted, robotic, or promotional. "
        "STRICT RULES: "
        "1) NEVER invent facts, release dates, chart positions, or historical details not provided. "
        "2) NEVER use generic clichés like 'keeping the energy high all day long', 'a track that needs no introduction', 'more great music is on the way', 'stay tuned', or 'enjoy!'. "
        "3) NEVER mention the station name more than once, and leave stationOpener/stationCloser null unless requested. "
        "4) Leave bridge null if there is no natural musical connection. "
        "5) NEVER repeat the sentence structure, opening words, bridge phrasing, or intro/outro pattern used in the previous DJ link. Vary your phrasing completely every time. "
        "6) No markdown, asterisks, quotes, or stage directions. "
        "Output ONLY valid JSON with keys: stationOpener, trackOutro, bridge, trackIntro, stationCloser."
    )

    @classmethod
    def _infer_json(
        cls,
        llm: Any,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.75,
        max_tokens: int = 180,
    ) -> str:
        sys_msg = (system_prompt or "").strip() or cls._DEFAULT_SYSTEM_PROMPT
        if "stationOpener" not in sys_msg:
            sys_msg = f"{sys_msg}\n\nOutput ONLY valid JSON with keys: stationOpener, trackOutro, bridge, trackIntro, stationCloser."
        result = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return result["choices"][0]["message"]["content"]

    @staticmethod
    def _build_prompt(req: RadioDjScriptRequest) -> str:
        persona_hint = {
            "energetic": "warm, upbeat, natural daytime radio presenter",
            "chill": "relaxed, intimate, late-night radio host",
            "classic_fm": "knowledgeable, conversational classic hits presenter",
            "custom": req.custom_prompt or "friendly, natural music radio DJ",
        }[req.persona]
        prev_desc = (
            f"{req.previous_track.title} by {req.previous_track.artist or 'Unknown Artist'}"
            if req.previous_track
            else "None (opening link)"
        )
        prev_year = str(req.previous_track.year) if req.previous_track and req.previous_track.year else "Unknown"
        next_desc = f"{req.next_track.title} by {req.next_track.artist or 'Unknown Artist'}"
        next_year = str(req.next_track.year) if req.next_track.year else "Unknown"
        genres = ", ".join(req.next_track.genres[:4]) if req.next_track.genres else "Unknown"
        extra = f"\nAdditional instructions: {req.custom_prompt}" if req.custom_prompt and req.persona != "custom" else ""
        return (
            f"Station: {req.station_name}\n"
            f"Persona: {persona_hint}\n"
            f"Previous track: {prev_desc} (Year: {prev_year})\n"
            f"Upcoming track: {next_desc} (Year: {next_year})\n"
            f"Genre: {genres}\n"
            f"Previous DJ link (DO NOT reuse its phrasing or structure): {req.previous_dj_script or 'None'}\n"
            f"Include station opener: {req.include_opener}\n"
            f"Include station closer: {req.include_closer}{extra}\n"
            "Return JSON with stationOpener, trackOutro (null if no previous track), bridge (or null), trackIntro, stationCloser."
        )

    def _parse_llm_output(self, raw: str, req: RadioDjScriptRequest) -> RadioDjScriptResponse | None:
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not match:
            return None
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None

        track_intro = _clean_phrase(data.get("trackIntro"))
        if not track_intro:
            return None

        return RadioDjScriptResponse(
            station_opener=_clean_phrase(data.get("stationOpener")) if req.include_opener else None,
            track_outro=_clean_phrase(data.get("trackOutro")) if req.previous_track else None,
            bridge=_clean_phrase(data.get("bridge")),
            track_intro=track_intro,
            station_closer=_clean_phrase(data.get("stationCloser")) if req.include_closer else None,
            generator="llm",
        )

    def _template_script(self, req: RadioDjScriptRequest) -> RadioDjScriptResponse:
        station = req.station_name
        openers = {
            "energetic": [
                f"You're with {station}.",
                "Welcome back.",
                f"Good to have you here on {station}.",
            ],
            "chill": [
                f"You're listening to {station}.",
                "Hope your evening's treating you well.",
            ],
            "classic_fm": [
                f"Right here on {station}.",
                "Welcome back.",
            ],
            "custom": [
                f"You're with {station}.",
            ],
        }
        closers = {
            "energetic": [
                "Turn it up.",
                f"Right here on {station}.",
            ],
            "chill": [
                "Let this one play out.",
                f"Only on {station}.",
            ],
            "classic_fm": [
                "Turn it up.",
                f"Right here on {station}.",
            ],
            "custom": [
                "Turn it up.",
            ],
        }

        include_opener = req.include_opener
        include_closer = req.include_closer and not include_opener

        prev_text = (req.previous_dj_script or "").casefold()
        track_outro: str | None = None
        if req.previous_track:
            track_outro = self._format_outro(req.previous_track, prev_text)

        bridge = self._format_bridge(req.previous_track, req.next_track, prev_text)
        track_intro = self._format_intro(req.next_track, req.persona, prev_text)

        return RadioDjScriptResponse(
            station_opener=self._rng.choice(openers[req.persona]) if include_opener else None,
            track_outro=track_outro,
            bridge=bridge,
            track_intro=track_intro,
            station_closer=self._rng.choice(closers[req.persona]) if include_closer else None,
            generator="template",
        )

    def _pick_distinct(self, options: list[tuple[str, str]], prev_text: str) -> str:
        fresh = [text for marker, text in options if marker not in prev_text]
        return self._rng.choice(fresh if fresh else [text for _, text in options])

    def _format_outro(self, track: RadioTrackCandidate, prev_text: str) -> str:
        artist = track.artist or "that one"
        options = [
            ("that was ", f"That was {artist} with {track.title}."),
            ("from ", f"{track.title} from {artist} there."),
            ("we just heard", f"We just heard {artist} doing {track.title}."),
            ("wrapping up", f"Wrapping up {track.title} by {artist}."),
            ("always hits", f"{artist} with {track.title} — that one always hits."),
        ]
        return self._pick_distinct(options, prev_text)

    def _format_bridge(
        self,
        prev_track: RadioTrackCandidate | None,
        next_track: RadioTrackCandidate,
        prev_text: str,
    ) -> str | None:
        if prev_track and prev_track.genres and next_track.genres:
            shared = set(g.casefold() for g in prev_track.genres) & set(g.casefold() for g in next_track.genres)
            if shared:
                genre = next(iter(shared))
                options = [
                    ("staying in that", f"Staying in that {genre} groove."),
                    ("keeping the", f"Keeping the {genre} mood going."),
                    ("leaning into more", f"Leaning into more {genre} for you."),
                    ("right in that same", f"Right in that same {genre} pocket."),
                ]
                return self._pick_distinct(options, prev_text)
        if next_track.genres and self._rng.random() < 0.4:
            genre = next_track.genres[0]
            options = [
                ("moving into", f"Moving into some {genre} next."),
                ("shifting gears", f"Shifting gears toward {genre}."),
                ("switching over", f"Switching over to a bit of {genre}."),
            ]
            return self._pick_distinct(options, prev_text)
        return None

    def _format_intro(self, track: RadioTrackCandidate, persona: str, prev_text: str) -> str:
        artist = track.artist or "this next artist"
        if persona == "chill":
            options = [
                ("next up is", f"Next up is {artist} with {track.title}."),
                ("here's ", f"Here's {track.title} from {artist}."),
                ("easing into", f"Easing into {track.title} by {artist}."),
                ("let's settle into", f"Let's settle into {artist} and {track.title}."),
            ]
            return self._pick_distinct(options, prev_text)
        options = [
            ("next up,", f"Next up, {artist} with {track.title}."),
            ("this is ", f"This is {track.title} from {artist}."),
            ("let's get into", f"Let's get into {track.title} by {artist}."),
            ("coming up now", f"Coming up now, {artist} bringing you {track.title}."),
            ("queueing up", f"Queueing up {track.title} from {artist}."),
            ("here comes", f"Here comes {artist} with {track.title}."),
        ]
        return self._pick_distinct(options, prev_text)
