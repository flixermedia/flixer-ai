from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from flixer_ai.config import Settings
from flixer_ai.karaoke import KaraokeManager, validate_item_id
from flixer_ai.main import _flixer_client, create_app


def _make_settings(tmp_path: Path, *, enabled: bool = True, karaoke_enabled: bool = True) -> Settings:
    return Settings(
        port=8094,
        data_dir=tmp_path,
        models_dir=tmp_path / "models",
        recommender_profile="classic",
        allow_downloads=True,
        flixer_url="http://flixer:8080",
        internal_token="test-token",
        enabled=enabled,
        karaoke_dir=tmp_path / "karaoke",
        karaoke_enabled=karaoke_enabled,
        karaoke_cache_max_bytes=200 * 1024 * 1024,
    )


def test_validate_item_id_rejects_traversal() -> None:
    assert validate_item_id("abc-123_XYZ") == "abc-123_XYZ"
    for bad in ["../etc/passwd", "foo/bar", "a b", ""]:
        try:
            validate_item_id(bad)
            raise AssertionError(f"Expected ValueError for {bad!r}")
        except ValueError:
            pass


def test_karaoke_prepare_and_stem_serving(tmp_path: Path, monkeypatch) -> None:
    app = create_app(_make_settings(tmp_path))

    class FakeClient:
        async def download_track_audio(self, item_id: str, dest_path: Path) -> None:
            dest_path.write_bytes(b"source-audio")

    def fake_separate(self, source_path: Path, output_dir: Path, on_progress=None):
        output_dir.mkdir(parents=True, exist_ok=True)
        vocals = output_dir / "track_(Vocals).wav"
        inst = output_dir / "track_(Instrumental).wav"
        vocals.write_bytes(b"RIFF-vocals")
        inst.write_bytes(b"RIFF-inst")
        return vocals, inst

    def fake_encode(self, wav_path: Path, dest_path: Path) -> None:
        dest_path.write_bytes(b"OPUS:" + wav_path.read_bytes())

    monkeypatch.setattr(KaraokeManager, "_probe_duration", lambda self, _p: 0.0)
    monkeypatch.setattr(KaraokeManager, "_separate_to_wavs", fake_separate)
    monkeypatch.setattr(KaraokeManager, "_encode_stem", fake_encode)

    app.dependency_overrides[_flixer_client] = lambda: FakeClient()

    headers = {"X-Flixer-Internal-Token": "test-token"}
    with TestClient(app) as client:
        res = client.post("/api/v1/karaoke/jobs", json={"item_id": "track-1"}, headers=headers)
        assert res.status_code == 200
        assert res.json()["data"]["status"] in {"processing", "ready"}

        # Poll until background task completes
        for _ in range(50):
            status_res = client.get("/api/v1/karaoke/jobs/track-1", headers=headers)
            assert status_res.status_code == 200
            if status_res.json()["data"]["status"] == "ready":
                break
            time.sleep(0.02)
        assert status_res.json()["data"]["status"] == "ready"
        assert status_res.json()["data"]["progress"] == 100

        vocals_res = client.get("/api/v1/karaoke/jobs/track-1/stems/vocals", headers=headers)
        assert vocals_res.status_code == 200
        assert vocals_res.content == b"OPUS:RIFF-vocals"

        inst_res = client.get(
            "/api/v1/karaoke/jobs/track-1/stems/instrumental",
            headers={**headers, "Range": "bytes=0-4"},
        )
        assert inst_res.status_code == 206
        assert inst_res.content == b"OPUS:"

        clear_res = client.delete("/api/v1/karaoke/cache", headers=headers)
        assert clear_res.status_code == 200
        assert clear_res.json()["data"]["removedTracks"] == 1


def test_karaoke_lru_eviction(tmp_path: Path) -> None:
    manager = KaraokeManager(tmp_path / "karaoke", tmp_path / "models", cache_max_bytes=100 * 1024 * 1024)
    manager.cache_max_bytes = 70  # Force tiny quota in test (~54 bytes per track)

    for idx, ts in enumerate([100.0, 200.0, 300.0]):
        d = manager.karaoke_dir / f"track-{idx}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "vocals.opus").write_bytes(b"a" * 15)
        (d / "instrumental.opus").write_bytes(b"b" * 15)
        (d / "meta.json").write_text(json.dumps({"lastAccessedAt": ts}), encoding="utf-8")

    manager._enforce_cache_quota()
    remaining = sorted(p.name for p in manager.karaoke_dir.iterdir() if p.is_dir())
    assert remaining == ["track-2"]


def test_karaoke_progressive_chunks_and_seek(tmp_path: Path, monkeypatch) -> None:
    app = create_app(_make_settings(tmp_path))

    class FakeClient:
        async def download_track_audio(self, item_id: str, dest_path: Path) -> None:
            dest_path.write_bytes(b"source-audio")

    monkeypatch.setattr(KaraokeManager, "_probe_duration", lambda self, _p: 25.0)
    monkeypatch.setattr(KaraokeManager, "_extract_chunk_wav", lambda self, _s, _st, _d, dest: dest.write_bytes(b"WAV"))

    def fake_separate(self, source_path: Path, output_dir: Path, on_progress=None):
        output_dir.mkdir(parents=True, exist_ok=True)
        vocals = output_dir / "track_(Vocals).wav"
        inst = output_dir / "track_(Instrumental).wav"
        vocals.write_bytes(b"RIFF-vocals")
        inst.write_bytes(b"RIFF-inst")
        return vocals, inst

    def fake_trim_encode(self, wav_path: Path, _trim: float, _dur: float, dest_mp3: Path) -> None:
        dest_mp3.write_bytes(b"MP3:" + wav_path.read_bytes())

    def fake_concat(self, _chunks_root: Path, _total: int, stem: str, dest_path: Path) -> None:
        dest_path.write_bytes(f"FULL:{stem}".encode("utf-8"))

    monkeypatch.setattr(KaraokeManager, "_separate_to_wavs", fake_separate)
    monkeypatch.setattr(KaraokeManager, "_trim_and_encode_mp3", fake_trim_encode)
    monkeypatch.setattr(KaraokeManager, "_concat_chunks", fake_concat)
    app.dependency_overrides[_flixer_client] = lambda: FakeClient()

    headers = {"X-Flixer-Internal-Token": "test-token"}
    with TestClient(app) as client:
        res = client.post("/api/v1/karaoke/jobs", json={"item_id": "track-prog", "start_seconds": 12.0}, headers=headers)
        assert res.status_code == 200

        for _ in range(50):
            status_res = client.get("/api/v1/karaoke/jobs/track-prog", headers=headers)
            if status_res.json()["data"]["status"] == "ready":
                break
            time.sleep(0.02)
        assert status_res.json()["data"]["status"] == "ready"
        assert client.get("/api/v1/karaoke/jobs/track-prog/stems/vocals", headers=headers).content == b"FULL:vocals"

