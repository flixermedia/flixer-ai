from __future__ import annotations

import math
import random
from typing import Protocol

import numpy as np

from .profiles import ClassicProfile, EmbeddingProfile, ProfileError
from .schemas import RadioTrackCandidate, ScoredItem


class TrackEmbedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


def track_to_text(track: RadioTrackCandidate) -> str:
    """Build a descriptive text string for semantic similarity scoring."""
    parts = [track.title]
    if track.artist:
        parts.append(f"by {track.artist}")
    if track.album:
        parts.append(f"from {track.album}")
    if track.year:
        parts.append(f"({track.year})")
    if track.genres:
        parts.append(" ".join(track.genres))
    return " ".join(parts)


def _genre_overlap(left: list[str], right: list[str]) -> float:
    left_set = {g.strip().casefold() for g in left if g.strip()}
    right_set = {g.strip().casefold() for g in right if g.strip()}
    if not left_set or not right_set:
        return 0.0
    union = len(left_set | right_set)
    return len(left_set & right_set) / union if union else 0.0


def _era_similarity(left_year: int | None, right_year: int | None) -> float:
    if left_year is None or right_year is None:
        return 0.0
    return math.exp(-abs(left_year - right_year) / 12.0)


def _loudness_similarity(left_lufs: float | None, right_lufs: float | None) -> float:
    if left_lufs is None or right_lufs is None:
        return 0.0
    return math.exp(-abs(left_lufs - right_lufs) / 6.0)


def _bpm_similarity(left_bpm: float | None, right_bpm: float | None) -> float:
    if left_bpm is None or right_bpm is None or left_bpm <= 0 or right_bpm <= 0:
        return 0.0
    diff = min(abs(left_bpm - right_bpm), abs(left_bpm - right_bpm * 2), abs(left_bpm * 2 - right_bpm))
    return math.exp(-diff / 18.0)


class RadioContinuityEngine:
    """Selects next radio tracks with smooth genre, era, acoustic, and semantic continuity."""

    def __init__(self, rng: random.Random | None = None) -> None:
        self._rng = rng or random.Random()
        self._embed_cache: dict[tuple[str, str], np.ndarray] = {}

    def rank_next_tracks(
        self,
        current_track: RadioTrackCandidate | None,
        recent_tracks: list[RadioTrackCandidate],
        candidates: list[RadioTrackCandidate],
        limit: int,
        profile: ClassicProfile | EmbeddingProfile,
        avoid_repeat_artist: bool = True,
        target_genre: str | None = None,
    ) -> tuple[list[ScoredItem], str]:
        if not candidates:
            return [], profile.name

        recent_ids = {t.id for t in recent_tracks}
        if current_track is not None:
            recent_ids.add(current_track.id)

        pool = [c for c in candidates if c.id not in recent_ids]
        if not pool:
            pool = [c for c in candidates if current_track is None or c.id != current_track.id] or list(candidates)

        current_artist = current_track.artist.casefold() if current_track and current_track.artist else None
        if avoid_repeat_artist and current_artist:
            other_artists = [c for c in pool if not c.artist or c.artist.casefold() != current_artist]
            if other_artists:
                pool = other_artists

        if target_genre:
            tg = target_genre.strip().casefold()
            genre_matches = [c for c in pool if any(g.strip().casefold() == tg for g in c.genres)]
            if genre_matches:
                pool = genre_matches

        if current_track is None and not recent_tracks:
            shuffled = list(pool)
            self._rng.shuffle(shuffled)
            return [
                ScoredItem(id=item.id, score=1.0, reason="radio_opener")
                for item in shuffled[:limit]
            ], profile.name

        anchors: list[tuple[RadioTrackCandidate, float]] = []
        if current_track is not None:
            anchors.append((current_track, 0.70))
        if recent_tracks:
            tail = recent_tracks[-3:]
            per_weight = 0.30 / len(tail)
            for t in tail:
                anchors.append((t, per_weight))

        semantic_scores = self._semantic_scores(anchors, pool, profile)
        distinct_artists = {c.artist.casefold() for c in pool if c.artist}
        recent_artists = {t.artist.casefold() for t in recent_tracks[-3:] if t.artist}

        scored: list[ScoredItem] = []
        for idx, candidate in enumerate(pool):
            base_sem = semantic_scores[idx]
            genre_score = 0.0
            era_score = 0.0
            lufs_score = 0.0
            bpm_score = 0.0
            total_weight = sum(w for _, w in anchors) or 1.0

            for anchor, weight in anchors:
                norm_w = weight / total_weight
                genre_score += norm_w * _genre_overlap(anchor.genres, candidate.genres)
                era_score += norm_w * _era_similarity(anchor.year, candidate.year)
                lufs_score += norm_w * _loudness_similarity(anchor.lufs, candidate.lufs)
                bpm_score += norm_w * _bpm_similarity(anchor.bpm, candidate.bpm)

            score = (
                0.45 * base_sem
                + 0.25 * genre_score
                + 0.15 * era_score
                + 0.08 * lufs_score
                + 0.07 * bpm_score
                + self._rng.uniform(0.0, 0.04)
            )

            cand_artist = candidate.artist.casefold() if candidate.artist else None
            if cand_artist and len(distinct_artists) > 2:
                if cand_artist == current_artist:
                    score -= 0.45
                elif cand_artist in recent_artists:
                    score -= 0.20

            reasons = []
            if genre_score >= 0.2:
                reasons.append("genre_match")
            if era_score >= 0.65:
                reasons.append("era_flow")
            if base_sem >= 0.4:
                reasons.append("semantic_vibe")
            if lufs_score >= 0.7 or bpm_score >= 0.7:
                reasons.append("acoustic_match")

            scored.append(
                ScoredItem(
                    id=candidate.id,
                    score=round(max(0.0, score), 4),
                    reason=",".join(reasons) if reasons else "continuity",
                )
            )

        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:limit], profile.name

    def _semantic_scores(
        self,
        anchors: list[tuple[RadioTrackCandidate, float]],
        pool: list[RadioTrackCandidate],
        profile: ClassicProfile | EmbeddingProfile,
    ) -> list[float]:
        if isinstance(profile, EmbeddingProfile):
            try:
                all_items = [a for a, _ in anchors] + pool
                missing_items: list[RadioTrackCandidate] = []
                missing_texts: list[str] = []
                for item in all_items:
                    txt = track_to_text(item)
                    key = (item.id, txt)
                    if key not in self._embed_cache:
                        missing_items.append(item)
                        missing_texts.append(txt)

                if missing_texts:
                    vecs = profile.embedder.embed(missing_texts)
                    for item, txt, vec in zip(missing_items, missing_texts, vecs):
                        if len(self._embed_cache) > 5000:
                            self._embed_cache.clear()
                        self._embed_cache[(item.id, txt)] = vec

                anchor_vecs = np.stack([self._embed_cache[(a.id, track_to_text(a))] for a, _ in anchors])
                pool_vecs = np.stack([self._embed_cache[(c.id, track_to_text(c))] for c in pool])
                weights = np.array([w for _, w in anchors], dtype=np.float32)
                weights = weights / (weights.sum() or 1.0)
                query_vec = (anchor_vecs * weights[:, None]).sum(axis=0)
                norm = float(np.linalg.norm(query_vec))
                if norm > 0:
                    query_vec = query_vec / norm
                sims = pool_vecs @ query_vec
                return [max(0.0, float(s)) for s in sims]
            except (ProfileError, Exception):
                pass

        # Fallback: lightweight pure-Python TF-IDF cosine similarity
        import re

        token_re = re.compile(r"[A-Za-z0-9']+")

        def tokenize(text: str) -> list[str]:
            return [tok.casefold() for tok in token_re.findall(text) if len(tok) > 1]

        docs = [tokenize(track_to_text(a)) for a, _ in anchors] + [tokenize(track_to_text(c)) for c in pool]
        vectors = ClassicProfile._vectors(docs)
        anchor_vecs = vectors[: len(anchors)]
        pool_vecs = vectors[len(anchors) :]
        total_w = sum(w for _, w in anchors) or 1.0
        results: list[float] = []
        for p_vec in pool_vecs:
            sim = sum((w / total_w) * ClassicProfile._cosine(a_vec, p_vec) for (_, w), a_vec in zip(anchors, anchor_vecs))
            results.append(sim)
        return results
