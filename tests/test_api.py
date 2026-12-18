import asyncio
import json
import logging
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from flixer_ai.config import Settings
from flixer_ai.flixer_client import signature
from flixer_ai.main import _flixer_client, _profile_manager, create_app, retry_runtime_configuration
from flixer_ai.profiles import ClassicProfile
from flixer_ai.schemas import MediaItem, RecommendationContext, WatchHistoryItem

USER_ID = "00000000-0000-4000-8000-000000000001"


def test_runtime_configuration_recovers_after_flixer_starts(tmp_path, monkeypatch) -> None:
    import flixer_ai.main as main

    calls = 0
    applied = threading.Event()
    original_set_interval = main.RecommendationCache.set_refresh_interval

    async def runtime_configuration(_client):
        nonlocal calls
        calls += 1
        if calls < 3:
            raise RuntimeError("Flixer is starting")
        return {"enabled": True, "profile": "classic", "allowDownloads": False, "cacheRefreshIntervalMinutes": 7}

    async def clear_cache(_client):
        return None

    def set_interval(cache, minutes):
        original_set_interval(cache, minutes)
        if minutes == 7:
            applied.set()

    monkeypatch.setattr(main, "RUNTIME_CONFIGURATION_RETRY_SECONDS", 0.01)
    monkeypatch.setattr(main.FlixerClient, "runtime_configuration", runtime_configuration)
    monkeypatch.setattr(main.FlixerClient, "clear_recommendation_cache", clear_cache)
    monkeypatch.setattr(main.RecommendationCache, "set_refresh_interval", set_interval)
    settings = Settings(port=8094, data_dir=tmp_path, models_dir=tmp_path / "models", recommender_profile="auto", allow_downloads=True, flixer_url="http://flixer", internal_token="shared-token")
    app = create_app(settings)

    with TestClient(app):
        assert applied.wait(timeout=5)
        assert app.state.profile_manager.settings.enabled is True
        assert app.state.profile_manager.requested_profile == "classic"
        assert app.state.profile_manager.settings.allow_downloads is False
        assert app.state.recommendation_cache.refresh_interval_minutes == 7
        assert calls == 3


def test_runtime_retry_does_not_override_a_newer_admin_update(monkeypatch) -> None:
    import flixer_ai.main as main

    monkeypatch.setattr(main, "RUNTIME_CONFIGURATION_RETRY_SECONDS", 0)

    async def check():
        started = asyncio.Event()
        release = asyncio.Event()

        async def runtime_configuration():
            started.set()
            await release.wait()
            return {"enabled": True, "profile": "classic", "allowDownloads": False, "cacheRefreshIntervalMinutes": 7}

        manager = SimpleNamespace(configure=AsyncMock())
        app = SimpleNamespace(state=SimpleNamespace(runtime_configuration_lock=asyncio.Lock(), runtime_configuration_generation=0, profile_manager=manager))
        task = asyncio.create_task(retry_runtime_configuration(app, SimpleNamespace(runtime_configuration=runtime_configuration), 0))
        await started.wait()
        app.state.runtime_configuration_generation += 1
        release.set()
        await task
        manager.configure.assert_not_awaited()

    asyncio.run(check())


class FakeFlixerClient:
    def __init__(self):
        self.recommendation_calls = 0
        self.cache_states = {}

    async def load_recommendation_cache(self, user_id):
        return self.cache_states.get(user_id, {"entries": {}, "lastRefreshAt": None})

    async def save_recommendation_cache(self, user_id, state):
        self.cache_states[user_id] = state

    async def clear_recommendation_cache(self):
        self.cache_states.clear()

    async def recommendation_context(self, user_id):
        assert str(user_id) == USER_ID
        self.recommendation_calls += 1
        return self.context()

    async def library_context(self):
        return self.context()

    @staticmethod
    def context():
        history_item = WatchHistoryItem(
            id="00000000-0000-4000-8000-000000000002",
            type="movie",
            title="Space adventure",
            genres=["Sci-Fi"],
            completed=True,
        )
        return RecommendationContext(
            candidates=[
                MediaItem(id=history_item.id, type="movie", title=history_item.title, genres=["Sci-Fi"]),
                MediaItem(id="00000000-0000-4000-8000-000000000003", type="movie", title="Space journey", genres=["Sci-Fi"]),
                MediaItem(id="00000000-0000-4000-8000-000000000004", type="movie", title="Cozy romance", genres=["Romance"]),
                MediaItem(id="00000000-0000-4000-8000-000000000006", type="album", title="Space soundtrack", genres=["Sci-Fi"]),
            ],
            history=[history_item],
        )


def test_recommendation_inference_reports_bounded_operational_metadata(tmp_path, caplog) -> None:
    settings = Settings(
        port=8094, data_dir=tmp_path, models_dir=tmp_path / "models", recommender_profile="classic",
        allow_downloads=False, flixer_url="http://flixer", internal_token="shared-token", enabled=True,
    )
    app = create_app(settings)
    app.dependency_overrides[_flixer_client] = lambda: FakeFlixerClient()
    app.dependency_overrides[_profile_manager] = lambda: SimpleNamespace(active_profile=ClassicProfile(), settings=settings)
    with caplog.at_level(logging.INFO, logger="flixer_ai"):
        response = TestClient(app).post(
            "/api/v1/recommendations",
            headers={"X-Flixer-Internal-Token": "shared-token"},
            json={"user_id": USER_ID, "limit": 5, "filters": {"types": ["movie"]}},
        )
    assert response.status_code == 200
    records = [record for record in caplog.records if record.getMessage().startswith("Recommendation refresh completed")]
    assert len(records) == 1
    assert records[0].model_profile == "classic"
    assert records[0].result_count == len(response.json()["data"]["items"])
    assert records[0].duration_ms >= 0


def test_recommend_requires_auth_and_returns_personalized_results(tmp_path) -> None:
    settings = Settings(
        port=8094,
        data_dir=tmp_path,
        models_dir=tmp_path / "models",
        recommender_profile="classic",
        allow_downloads=False,
        flixer_url="http://flixer",
        internal_token="shared-token",
        enabled=True,
    )
    app = create_app(settings)
    flixer_client = FakeFlixerClient()
    app.dependency_overrides[_flixer_client] = lambda: flixer_client

    with TestClient(app) as client:
        unauthorized = client.post("/api/v1/recommendations", json={"user_id": USER_ID})
        assert unauthorized.status_code == 401

        response = client.post(
            "/api/v1/recommendations",
            headers={"X-Flixer-Internal-Token": "shared-token"},
            json={"user_id": USER_ID, "limit": 5, "filters": {"types": ["movie"], "genres": ["sci-fi"]}},
        )
        cached = client.post(
            "/api/v1/recommendations",
            headers={"X-Flixer-Internal-Token": "shared-token"},
            json={"user_id": USER_ID, "limit": 5, "filters": {"types": ["movie"], "genres": ["sci-fi"]}},
        )

    assert response.status_code == 200
    result = response.json()["data"]["items"]
    assert [item["id"] for item in result] == ["00000000-0000-4000-8000-000000000003"]
    assert 0 < result[0]["score"] <= 1
    assert cached.json() == response.json()
    assert flixer_client.recommendation_calls == 1


def test_missing_cache_refresh_requires_auth_and_stores_fresh_results(tmp_path) -> None:
    settings = Settings(
        port=8094, data_dir=tmp_path, models_dir=tmp_path / "models", recommender_profile="classic",
        allow_downloads=False, flixer_url="http://flixer", internal_token="shared-token", enabled=True,
    )
    app = create_app(settings)
    flixer_client = FakeFlixerClient()
    app.dependency_overrides[_flixer_client] = lambda: flixer_client
    request = {"user_id": USER_ID, "limit": 20, "filters": {"types": ["album"]}}

    with TestClient(app) as client:
        assert client.post("/api/v1/recommendations/refresh", json=request).status_code == 401
        response = client.post("/api/v1/recommendations/refresh", headers={"X-Flixer-Internal-Token": "shared-token"}, json=request)

    assert response.status_code == 200
    assert [item["id"] for item in response.json()["data"]["items"]] == ["00000000-0000-4000-8000-000000000006"]
    entries = flixer_client.cache_states[USER_ID]["entries"]
    assert next(iter(entries.values()))["items"] == response.json()["data"]["items"]


def test_music_and_screen_recommendations_do_not_share_cached_results(tmp_path) -> None:
    settings = Settings(
        port=8094,
        data_dir=tmp_path,
        models_dir=tmp_path / "models",
        recommender_profile="classic",
        allow_downloads=False,
        flixer_url="http://flixer",
        internal_token="shared-token",
        enabled=True,
    )
    app = create_app(settings)
    flixer_client = FakeFlixerClient()
    app.dependency_overrides[_flixer_client] = lambda: flixer_client
    app.dependency_overrides[_profile_manager] = lambda: SimpleNamespace(
        active_profile=ClassicProfile(),
        settings=settings,
    )
    headers = {"X-Flixer-Internal-Token": "shared-token"}
    client = TestClient(app)

    movies = client.post(
        "/api/v1/recommendations",
        headers=headers,
        json={"user_id": USER_ID, "limit": 5, "filters": {"types": ["movie"]}},
    )
    music = client.post(
        "/api/v1/recommendations",
        headers=headers,
        json={"user_id": USER_ID, "limit": 5, "filters": {"types": ["album"]}},
    )
    cached_music = client.post(
        "/api/v1/recommendations",
        headers=headers,
        json={"user_id": USER_ID, "limit": 5, "filters": {"types": ["album"]}},
    )

    assert movies.status_code == 200
    assert [item["id"] for item in movies.json()["data"]["items"]] == ["00000000-0000-4000-8000-000000000003"]
    assert music.status_code == 200
    assert [item["id"] for item in music.json()["data"]["items"]] == ["00000000-0000-4000-8000-000000000006"]
    assert cached_music.json() == music.json()
    assert flixer_client.recommendation_calls == 2


def test_similar_returns_404_for_missing_media_item(tmp_path) -> None:
    settings = Settings(
        port=8094,
        data_dir=tmp_path,
        models_dir=tmp_path / "models",
        recommender_profile="classic",
        allow_downloads=False,
        flixer_url="http://flixer",
        internal_token="shared-token",
        enabled=True,
    )
    app = create_app(settings)
    app.dependency_overrides[_flixer_client] = lambda: FakeFlixerClient()

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/recommendations/similar",
            headers={"X-Flixer-Internal-Token": "shared-token"},
            json={"item_id": "00000000-0000-4000-8000-000000000005"},
        )

    assert response.status_code == 404


def test_admin_controls_require_signed_requests_and_update_runtime_profile(tmp_path) -> None:
    settings = Settings(
        port=8094,
        data_dir=tmp_path,
        models_dir=tmp_path / "models",
        recommender_profile="classic",
        allow_downloads=False,
        flixer_url="http://flixer",
        internal_token="shared-token",
    )
    app = create_app(settings)
    flixer_client = FakeFlixerClient()
    app.dependency_overrides[_flixer_client] = lambda: flixer_client

    def signed_headers(path: str, method: str, body: bytes = b"") -> dict[str, str]:
        timestamp = str(int(time.time()))
        return {
            "X-Flixer-AI-Timestamp": timestamp,
            "X-Flixer-AI-Signature": signature("shared-token", timestamp, method, path, body),
        }

    with TestClient(app) as client:
        assert client.get("/api/v1/admin/status").status_code == 401

        config_body = json.dumps(
            {
                "enabled": True,
                "profile": "classic",
                "allow_downloads": True,
                "cache_refresh_interval_minutes": 5,
            },
            separators=(",", ":"),
        ).encode()
        configured = client.put(
            "/api/v1/admin/config",
            content=config_body,
            headers={
                **signed_headers("/api/v1/admin/config", "PUT", config_body),
                "Content-Type": "application/json",
            },
        )
        assert configured.status_code == 200
        assert configured.json()["data"]["status"]["allowDownloads"] is True
        assert configured.json()["data"]["status"]["requestedProfile"] == "classic"
        assert configured.json()["data"]["recommendationCache"]["refreshIntervalMinutes"] == 5

        status_response = client.get("/api/v1/admin/status", headers=signed_headers("/api/v1/admin/status", "GET"))
        assert status_response.status_code == 200
        assert status_response.json()["data"]["recommendationCache"]["refreshIntervalMinutes"] == 5
        events = client.get("/api/v1/admin/events", headers=signed_headers("/api/v1/admin/events", "GET"))
        assert events.status_code == 200
        assert any("AI configuration updated" in event["message"] for event in events.json()["data"]["items"]["events"])


def test_admin_can_force_refresh_a_users_recommendations(tmp_path) -> None:
    settings = Settings(
        port=8094,
        data_dir=tmp_path,
        models_dir=tmp_path / "models",
        recommender_profile="classic",
        allow_downloads=False,
        flixer_url="http://flixer",
        internal_token="shared-token",
        enabled=True,
    )
    app = create_app(settings)
    flixer_client = FakeFlixerClient()
    app.dependency_overrides[_flixer_client] = lambda: flixer_client
    path = f"/api/v1/admin/users/{USER_ID}/recommendations/refresh"
    timestamp = str(int(time.time()))
    headers = {
        "X-Flixer-AI-Timestamp": timestamp,
        "X-Flixer-AI-Signature": signature("shared-token", timestamp, "POST", path),
    }

    with TestClient(app) as client:
        unauthorized = client.post(path)
        refreshed = client.post(path, headers=headers)
        cached = client.post(
            "/api/v1/recommendations",
            headers={"X-Flixer-Internal-Token": "shared-token"},
            json={"user_id": USER_ID, "limit": 20, "filters": {"types": ["movie", "series", "video"]}},
        )

    assert unauthorized.status_code == 401
    assert refreshed.status_code == 200
    assert cached.json() == refreshed.json()
    assert flixer_client.recommendation_calls == 1


def test_admin_rejects_invalid_recommendation_cache_refresh_interval(tmp_path) -> None:
    settings = Settings(
        port=8094,
        data_dir=tmp_path,
        models_dir=tmp_path / "models",
        recommender_profile="classic",
        allow_downloads=False,
        flixer_url="http://flixer",
        internal_token="shared-token",
    )
    app = create_app(settings)

    def signed_headers(path: str, method: str, body: bytes = b"") -> dict[str, str]:
        timestamp = str(int(time.time()))
        return {
            "X-Flixer-AI-Timestamp": timestamp,
            "X-Flixer-AI-Signature": signature("shared-token", timestamp, method, path, body),
        }

    with TestClient(app) as client:
        config_body = json.dumps(
            {
                "enabled": False,
                "profile": "classic",
                "allow_downloads": False,
                "cache_refresh_interval_minutes": 0,
            },
            separators=(",", ":"),
        ).encode()
        response = client.put(
            "/api/v1/admin/config",
            content=config_body,
            headers={
                **signed_headers("/api/v1/admin/config", "PUT", config_body),
                "Content-Type": "application/json",
            },
        )

    assert response.status_code == 422


def test_recommendation_cache_miss_reuses_previous_user_results(tmp_path) -> None:
    settings = Settings(
        port=8094,
        data_dir=tmp_path,
        models_dir=tmp_path / "models",
        recommender_profile="classic",
        allow_downloads=False,
        flixer_url="http://flixer",
        internal_token="shared-token",
        enabled=True,
    )
    app = create_app(settings)
    flixer_client = FakeFlixerClient()
    app.dependency_overrides[_flixer_client] = lambda: flixer_client

    with TestClient(app) as client:
        headers = {"X-Flixer-Internal-Token": "shared-token"}
        first = client.post("/api/v1/recommendations", headers=headers, json={"user_id": USER_ID})
        cached_for_different_query = client.post(
            "/api/v1/recommendations",
            headers=headers,
            json={"user_id": USER_ID, "filters": {"genres": ["sci-fi"]}},
        )

    assert first.status_code == 200
    assert cached_for_different_query.status_code == 200
    assert cached_for_different_query.json() == first.json()
    assert flixer_client.recommendation_calls == 1


def test_recommendations_are_rejected_when_ai_is_disabled(tmp_path) -> None:
    settings = Settings(
        port=8094,
        data_dir=tmp_path,
        models_dir=tmp_path / "models",
        recommender_profile="classic",
        allow_downloads=False,
        flixer_url="http://flixer",
        internal_token="shared-token",
    )
    app = create_app(settings)

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/recommendations",
            headers={"X-Flixer-Internal-Token": "shared-token"},
            json={"user_id": USER_ID},
        )

    assert response.status_code == 503
    assert response.json()["error"]["message"] == "AI recommendations are disabled."
