from __future__ import annotations

import asyncio
import random
from pathlib import Path

from fastapi.testclient import TestClient

from flixer_ai.config import Settings
from flixer_ai.main import create_app
from flixer_ai.profiles import ClassicProfile
from flixer_ai.radio_continuity import RadioContinuityEngine
from flixer_ai.radio_dj import RadioDjGenerator
from flixer_ai.schemas import RadioDjScriptRequest, RadioTrackCandidate


def _track(
    track_id: str,
    title: str,
    artist: str,
    year: int,
    genres: list[str],
    lufs: float = -10.0,
) -> RadioTrackCandidate:
    return RadioTrackCandidate(
        id=track_id,
        title=title,
        artist=artist,
        album=f"{title} Album",
        year=year,
        genres=genres,
        lufs=lufs,
        duration_seconds=210.0,
    )


def test_continuity_prefers_genre_and_era_and_avoids_same_artist() -> None:
    engine = RadioContinuityEngine(rng=random.Random(42))
    current = _track("t1", "Starboy", "The Weeknd", 2016, ["synth-pop", "r&b"])
    candidates = [
        _track("t2", "I Feel It Coming", "The Weeknd", 2016, ["synth-pop", "r&b"]),
        _track("t3", "Midnight City", "M83", 2011, ["synth-pop", "electronic"]),
        _track("t4", "Master of Puppets", "Metallica", 1986, ["thrash metal"]),
    ]

    items, model_used = engine.rank_next_tracks(current, [], candidates, limit=3, profile=ClassicProfile())
    assert model_used == "classic"
    assert [item.id for item in items][0] == "t3"
    assert items[-1].id == "t4"


def test_continuity_excludes_recent_tracks_when_pool_has_others() -> None:
    engine = RadioContinuityEngine(rng=random.Random(1))
    current = _track("t1", "Track 1", "Artist A", 2020, ["pop"])
    recent = [_track("t2", "Track 2", "Artist B", 2020, ["pop"])]
    candidates = [current, recent[0], _track("t3", "Track 3", "Artist C", 2021, ["pop"])]

    items, _ = engine.rank_next_tracks(current, recent, candidates, limit=5, profile=ClassicProfile())
    assert [item.id for item in items] == ["t3"]


def test_dj_generator_template_fallback_returns_composable_slots(tmp_path: Path) -> None:
    dj = RadioDjGenerator(models_dir=tmp_path, rng=random.Random(7))
    req = RadioDjScriptRequest(
        station_name="Flixer Radio",
        previous_track=_track("t1", "Starboy", "The Weeknd", 2016, ["synth-pop"]),
        next_track=_track("t2", "Teenage Dream", "Katy Perry", 2010, ["pop"]),
        persona="energetic",
        use_llm=False,
        include_opener=True,
        include_closer=False,
    )
    res = asyncio.run(dj.generate_script(req))
    assert res.generator == "template"
    assert res.station_opener is not None
    assert res.track_outro is not None and "Starboy" in res.track_outro
    assert "Teenage Dream" in res.track_intro
    assert res.station_closer is None

    res2 = asyncio.run(
        dj.generate_script(
            RadioDjScriptRequest(
                station_name="Flixer Radio",
                previous_track=_track("t2", "Teenage Dream", "Katy Perry", 2010, ["pop"]),
                next_track=_track("t3", "Blinding Lights", "The Weeknd", 2019, ["pop"]),
                previous_dj_script=" ".join(
                    p for p in [res.station_opener, res.track_outro, res.bridge, res.track_intro, res.station_closer] if p
                ),
                persona="energetic",
                use_llm=False,
                include_opener=False,
                include_closer=False,
            )
        )
    )
    assert res2.track_outro != res.track_outro
    assert res2.track_intro.split(" ")[0:2] != res.track_intro.split(" ")[0:2]


def test_radio_endpoints_require_internal_auth_and_return_results(tmp_path: Path) -> None:
    settings = Settings(
        port=8094,
        flixer_url="http://localhost:8081",
        internal_token="test-secret",
        data_dir=tmp_path,
        models_dir=tmp_path,
        allow_downloads=False,
        recommender_profile="classic",
        enabled=False,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        unauth = client.post("/api/v1/radio/next-tracks", json={"candidates": []})
        assert unauth.status_code == 401

        resp = client.post(
            "/api/v1/radio/next-tracks",
            headers={"x-flixer-internal-token": "test-secret"},
            json={
                "current_track": {"id": "1", "title": "Song A", "artist": "Artist A", "year": 2015, "genres": ["pop"]},
                "candidates": [
                    {"id": "2", "title": "Song B", "artist": "Artist B", "year": 2014, "genres": ["pop"]},
                    {"id": "3", "title": "Song C", "artist": "Artist C", "year": 1975, "genres": ["jazz"]},
                ],
                "limit": 2,
            },
        )
        assert resp.status_code == 200
        body = resp.json()["data"]
        assert body["items"][0]["id"] == "2"

        dj_resp = client.post(
            "/api/v1/radio/dj-script",
            headers={"x-flixer-internal-token": "test-secret"},
            json={
                "station_name": "Flixer Radio",
                "next_track": {"id": "2", "title": "Teenage Dream", "artist": "Katy Perry", "year": 2010, "genres": ["pop"]},
                "use_llm": False,
            },
        )
        assert dj_resp.status_code == 200
        assert "Teenage Dream" in dj_resp.json()["data"]["trackIntro"]
