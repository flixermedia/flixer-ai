from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic.alias_generators import to_camel


class CamelModel(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


class RecommendationFilters(CamelModel):
    types: list[str] | None = Field(default=None, max_length=7)
    genres: list[str] | None = Field(default=None, max_length=30)
    year_from: int | None = Field(default=None, ge=1800, le=2200)
    year_to: int | None = Field(default=None, ge=1800, le=2200)

    @model_validator(mode="after")
    def valid_year_range(self) -> RecommendationFilters:
        if self.year_from is not None and self.year_to is not None and self.year_from > self.year_to:
            raise ValueError("year_from cannot be greater than year_to.")
        return self


class RecommendRequest(CamelModel):
    user_id: UUID
    limit: int = Field(default=20, ge=1, le=100)
    filters: RecommendationFilters | None = None


class SimilarRequest(CamelModel):
    item_id: UUID
    user_id: UUID | None = None
    limit: int = Field(default=20, ge=1, le=100)
    filters: RecommendationFilters | None = None


class MediaItem(CamelModel):
    id: str
    type: str
    title: str
    year: int | None = None
    overview: str | None = None
    tagline: str | None = None
    genres: list[str] = Field(default_factory=list)
    studios: list[str] = Field(default_factory=list)
    cast: list[Any] = Field(default_factory=list)
    crew: list[Any] = Field(default_factory=list)
    artist: str | None = None
    parent_title: str | None = None
    parent_genres: list[str] = Field(default_factory=list)


class WatchHistoryItem(MediaItem):
    position_seconds: float = 0
    duration_seconds: float = 0
    completed: bool = False
    updated_at: str | None = None


class FavoriteItem(MediaItem):
    created_at: str | None = None


class RecommendationFeedbackItem(MediaItem):
    feedback: Literal["dismiss", "more_like_this", "less_like_this"]


class RecommendationContext(CamelModel):
    candidates: list[MediaItem] = Field(default_factory=list)
    history: list[WatchHistoryItem] = Field(default_factory=list)
    favorites: list[FavoriteItem] = Field(default_factory=list)
    feedback: list[RecommendationFeedbackItem] = Field(default_factory=list)


class ScoredItem(CamelModel):
    id: str
    score: float
    reason: str | None = None


class RecommendationResponse(CamelModel):
    items: list[ScoredItem]


class RadioTrackCandidate(CamelModel):
    id: str
    title: str
    artist: str | None = None
    album: str | None = None
    year: int | None = None
    genres: list[str] = Field(default_factory=list)
    lufs: float | None = None
    bpm: float | None = None
    duration_seconds: float | None = None


class RadioNextTracksRequest(CamelModel):
    current_track: RadioTrackCandidate | None = None
    recent_tracks: list[RadioTrackCandidate] = Field(default_factory=list)
    candidates: list[RadioTrackCandidate] = Field(default_factory=list)
    limit: int = Field(default=5, ge=1, le=25)
    avoid_repeat_artist: bool = True
    target_genre: str | None = Field(default=None, max_length=100)


class RadioNextTracksResponse(CamelModel):
    items: list[ScoredItem]
    model_used: str


class RadioDjScriptRequest(CamelModel):
    station_name: str = Field(default="Flixer Radio", min_length=1, max_length=100)
    previous_track: RadioTrackCandidate | None = None
    next_track: RadioTrackCandidate
    previous_dj_script: str | None = Field(default=None, max_length=2000)
    persona: Literal["energetic", "chill", "classic_fm", "custom"] = "energetic"
    custom_prompt: str | None = Field(default=None, max_length=2000)
    system_prompt: str | None = Field(default=None, max_length=8000)
    temperature: float = Field(default=0.75, ge=0.1, le=1.5)
    max_tokens: int = Field(default=180, ge=60, le=400)
    use_llm: bool = True
    allow_downloads: bool = False
    include_opener: bool = True
    include_closer: bool = True


class RadioDjScriptResponse(CamelModel):
    station_opener: str | None = None
    track_outro: str | None = None
    bridge: str | None = None
    track_intro: str
    station_closer: str | None = None
    generator: Literal["llm", "template"]


class RadioTtsSynthesizeRequest(CamelModel):
    text: str = Field(min_length=1, max_length=1000)
    voice_id: str = Field(default="en_US-lessac-medium", min_length=1, max_length=128)
    allow_downloads: bool = True


class KaraokeSeparateRequest(CamelModel):
    item_id: str = Field(min_length=1, max_length=128)
    start_seconds: float = Field(default=0.0, ge=0.0)


class KaraokeStatusResponse(CamelModel):
    itemId: str
    status: Literal["idle", "processing", "ready", "failed"]
    progress: int = Field(default=0, ge=0, le=100)
    error: str | None = None
    model: str | None = None
    chunksReady: list[int] | None = None
    totalChunks: int | None = None
    chunkDurationSeconds: float = 10.0
    durationSeconds: float | None = None


class LyricsAutoSyncRequest(CamelModel):
    item_id: str = Field(min_length=1, max_length=128)
    audio_path: str = Field(min_length=1, max_length=2048)
    lyrics: str = Field(default="")
    mode: Literal["line", "word"] = "line"
    language: str | None = Field(default=None, max_length=16)


class LyricsAutoSyncWord(CamelModel):
    text: str
    timeMs: int | None = None
    confidence: float | None = None
    alternatives: list[str] = Field(default_factory=list)


class LyricsAutoSyncLine(CamelModel):
    text: str
    timeMs: int | None = None
    endMs: int | None = None
    words: list[LyricsAutoSyncWord] = Field(default_factory=list)


class LyricsAutoSyncResponse(CamelModel):
    lrc: str
    mode: Literal["line", "word"]
    usedVocalStem: bool = False
    lines: list[LyricsAutoSyncLine] = Field(default_factory=list)


class LyricsAutoSyncJobResponse(CamelModel):
    itemId: str
    status: Literal["idle", "processing", "ready", "failed"]
    progress: int = Field(default=0, ge=0, le=100)
    stage: str | None = None
    error: str | None = None
    partialResult: LyricsAutoSyncResponse | None = None
    result: LyricsAutoSyncResponse | None = None
