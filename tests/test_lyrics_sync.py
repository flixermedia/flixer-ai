from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from flixer_ai.config import Settings
from flixer_ai.lyrics_sync import (
    LyricsSyncService,
    annotate_word_possibilities,
    map_aligned_words_to_lines,
    prepare_lines,
    serialize_aligned_lines,
)
from flixer_ai.main import create_app


def test_prepare_lines_skips_sections_and_strips_old_timestamps():
    raw = "[ti:Test]\n[Verse 1]\n[00:10.00]<00:10.00>Hello <00:10.50>world\n\n[Chorus]\nSecond line\n"
    prepared = prepare_lines(raw)
    assert [p["text"] for p in prepared] == ["[Verse 1]", "Hello world", "", "[Chorus]", "Second line"]
    assert [p["syncable"] for p in prepared] == [False, True, False, False, True]
    assert prepared[1]["words"] == ["Hello", "world"]


def test_map_and_serialize_line_and_word_modes():
    prepared = prepare_lines("[Verse 1]\nHello world\nNext line")
    mapped = map_aligned_words_to_lines(
        prepared,
        [("Hello", 1000, 1400, 0.9), ("world", 1450, 2100, 0.8), ("Next", 3000, 3400, 0.7), ("line", 3450, 4000, 0.95)],
    )
    for idx, p in enumerate(prepared):
        mapped[idx]["syncable"] = p["syncable"]

    line_lrc = serialize_aligned_lines(mapped, "line")
    assert line_lrc == "[Verse 1]\n[00:01.00]Hello world\n[00:02.10]\n[00:03.00]Next line\n[00:04.00]"

    word_lrc = serialize_aligned_lines(mapped, "word")
    assert word_lrc == "[Verse 1]\n[00:01.00]<00:01.00>Hello <00:01.45>world\n[00:02.10]\n[00:03.00]<00:03.00>Next <00:03.45>line\n[00:04.00]"


def test_annotate_word_possibilities_flags_mismatches():
    prepared = prepare_lines("I hold the morning light")
    mapped = map_aligned_words_to_lines(
        prepared,
        [
            ("I", 100, 200, 0.9),
            ("hold", 200, 500, 0.3),
            ("the", 500, 600, 0.9),
            ("morning", 600, 900, 0.4),
            ("light", 900, 1200, 0.95),
        ],
    )
    annotate_word_possibilities(mapped, ["I", "whole", "the", "mourning", "light"])
    words = mapped[0]["words"]
    assert words[0]["alternatives"] == []
    assert words[1]["alternatives"] == ["hold", "whole"]
    assert words[2]["alternatives"] == []
    assert words[3]["alternatives"] == ["morning", "mourning"]
    assert words[4]["alternatives"] == []


def test_lyrics_sync_prefers_cached_vocal_stem_and_aligns(tmp_path: Path):
    audio_file = tmp_path / "song.wav"
    audio_file.write_bytes(b"RIFF")
    vocal_file = tmp_path / "vocals.wav"
    vocal_file.write_bytes(b"RIFF")

    karaoke = SimpleNamespace(_stem_file=lambda item_id, stem: vocal_file)
    fake_model = MagicMock()
    fake_model.align.return_value = SimpleNamespace(
        segments=[
            SimpleNamespace(
                words=[
                    SimpleNamespace(word="Hello", start=1.2, end=1.6, probability=0.9),
                    SimpleNamespace(word="world", start=1.65, end=2.2, probability=0.4),
                ]
            )
        ]
    )
    fake_model.transcribe.return_value = SimpleNamespace(
        segments=[
            SimpleNamespace(
                words=[
                    SimpleNamespace(word="Hello"),
                    SimpleNamespace(word="word"),
                ]
            )
        ]
    )

    service = LyricsSyncService()
    service._model = fake_model
    service._load_audio_16k = lambda source: (source, "audio")  # type: ignore[method-assign]

    res = asyncio.run(service.auto_sync(
        item_id="track-1",
        audio_path=str(audio_file),
        lyrics="[Verse 1]\nHello world",
        mode="word",
        karaoke=karaoke,  # type: ignore[arg-type]
    ))
    assert res["usedVocalStem"] is True
    assert "<00:01.20>Hello <00:01.65>world" in res["lrc"]
    assert res["lines"][1]["words"][1]["alternatives"] == ["world", "word"]
    fake_model.align.assert_called_once()
    assert fake_model.align.call_args[0][0] == (vocal_file, "audio")


def test_lyrics_sync_transcribes_when_empty(tmp_path: Path):
    audio_file = tmp_path / "song.wav"
    audio_file.write_bytes(b"RIFF")

    def fake_fw_transcribe(audio, **kwargs):
        segments = [
            SimpleNamespace(
                text="First line",
                start=2.0,
                end=3.5,
                words=[
                    SimpleNamespace(word="First", start=2.0, probability=0.95),
                    SimpleNamespace(word="line", start=2.5, probability=0.88),
                ],
            ),
            SimpleNamespace(
                text="Second line",
                start=4.0,
                end=6.0,
                words=[
                    SimpleNamespace(word="Second", start=4.0, probability=0.92),
                    SimpleNamespace(word="line", start=4.5, probability=0.90),
                ],
            ),
        ]
        return iter(segments), SimpleNamespace(duration=12.0)

    fake_fw_model = MagicMock()
    fake_fw_model.transcribe.side_effect = fake_fw_transcribe

    service = LyricsSyncService()
    service._fw_model = fake_fw_model
    service._load_audio_16k = lambda source: b"audio"  # type: ignore[method-assign]

    progress_events: list[tuple[int, str, str | None]] = []
    res = asyncio.run(service.auto_sync(
        item_id="track-2",
        audio_path=str(audio_file),
        lyrics="",
        mode="line",
        on_progress=lambda pct, msg, partial: progress_events.append((pct, msg, partial["lrc"] if partial else None)),
    ))
    assert res["usedVocalStem"] is False
    assert res["lrc"] == "[00:02.00]First line\n[00:03.50]\n[00:04.00]Second line\n[00:06.00]"
    partial_lrcs = [lrc for _, _, lrc in progress_events if lrc]
    assert len(partial_lrcs) == 2
    assert partial_lrcs[0] == "[00:02.00]First line\n[00:03.50]"


def test_lyrics_auto_sync_async_job_endpoints(tmp_path: Path):
    settings = replace(Settings.from_env(), data_dir=tmp_path, internal_token="secret-tok")
    app = create_app(settings)
    audio_file = tmp_path / "track.mp3"
    audio_file.write_bytes(b"ID3")

    fake_model = MagicMock()
    fake_model.align.return_value = SimpleNamespace(
        segments=[SimpleNamespace(words=[SimpleNamespace(word="One", start=1.0, end=1.5, probability=0.9)])]
    )
    fake_model.transcribe.return_value = SimpleNamespace(
        segments=[SimpleNamespace(words=[SimpleNamespace(word="Won")])]
    )
    app.state.lyrics_sync._model = fake_model
    app.state.lyrics_sync._load_audio_16k = lambda source: b"audio"  # type: ignore[method-assign]

    with TestClient(app) as client:
        res = client.post(
            "/api/v1/lyrics/sync",
            headers={"X-Flixer-Internal-Token": "secret-tok"},
            json={"item_id": "t1", "audio_path": str(audio_file), "lyrics": "One", "mode": "word"},
        )
        assert res.status_code == 200
        job = res.json()["data"]
        assert job["status"] in {"processing", "ready"}

        for _ in range(25):
            st = client.get(
                "/api/v1/lyrics/sync/t1",
                headers={"X-Flixer-Internal-Token": "secret-tok"},
            )
            assert st.status_code == 200
            body = st.json()["data"]
            if body["status"] == "ready":
                assert "<00:01.00>One" in body["result"]["lrc"]
                assert body["result"]["lines"][0]["words"][0]["alternatives"] == ["One", "Won"]
                break
            time.sleep(0.05)
        else:
            raise AssertionError("Auto-sync job did not finish in time")


def test_split_transcribed_words_by_punctuation_and_pauses():
    from flixer_ai.lyrics_sync import split_transcribed_words_into_lines

    words = [
        {"text": "Hello", "timeMs": 1000, "_endMs": 1300, "confidence": 0.9, "alternatives": []},
        {"text": "world,", "timeMs": 1320, "_endMs": 1600, "confidence": 0.9, "alternatives": []},
        {"text": "coffee", "timeMs": 1620, "_endMs": 1900, "confidence": 0.9, "alternatives": []},
        {"text": "is", "timeMs": 1920, "_endMs": 2050, "confidence": 0.9, "alternatives": []},
        {"text": "cold", "timeMs": 2060, "_endMs": 2300, "confidence": 0.9, "alternatives": []},
        {"text": "next", "timeMs": 3800, "_endMs": 4100, "confidence": 0.9, "alternatives": []},
        {"text": "verse!", "timeMs": 4120, "_endMs": 4500, "confidence": 0.9, "alternatives": []},
    ]
    lines = split_transcribed_words_into_lines(words)
    assert [l["text"] for l in lines] == ["Hello world,", "coffee is cold", "next verse!"]
    lrc = serialize_aligned_lines(lines, "word")
    assert "\n[00:01.60]\n" not in lrc
    assert "[00:02.30]\n[00:03.80]" in lrc
