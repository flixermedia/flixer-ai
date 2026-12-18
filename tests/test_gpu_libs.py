from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from flixer_ai.config import Settings
from flixer_ai.gpu_libs import GpuLibsManager
from flixer_ai.main import create_app


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        port=8094,
        data_dir=tmp_path,
        models_dir=tmp_path / "models",
        recommender_profile="classic",
        allow_downloads=True,
        flixer_url="http://flixer:8080",
        internal_token="test-token",
        enabled=True,
        karaoke_dir=tmp_path / "karaoke",
        karaoke_enabled=True,
        karaoke_cache_max_bytes=200 * 1024 * 1024,
    )


def test_gpu_libs_gates_ai_when_gpu_detected_without_install(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("FLIXER_AI_FORCE_GPU_DETECTED", "1")
    app = create_app(_make_settings(tmp_path))

    assert app.state.gpu_libs.gpu_detected() is True
    assert app.state.gpu_libs.is_installed() is False
    assert app.state.gpu_libs.is_ai_allowed() is False

    headers = {"X-Flixer-Internal-Token": "test-token"}
    with TestClient(app) as client:
        res = client.post("/api/v1/karaoke/jobs", json={"item_id": "track-1"}, headers=headers)
        assert res.status_code == 503
        assert "GPU libraries are not installed" in res.json()["error"]["message"]

        with client.websocket_connect("/api/v1/admin/gpu/ws", headers=headers) as ws:
            msg = ws.receive_json()
            assert msg["type"] == "status"
            assert msg["gpuDetected"] is True
            assert msg["installed"] is False
            assert msg["aiAllowed"] is False
            assert msg["status"] == "not_installed"


def test_gpu_libs_install_marks_ready_and_allows_ai(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("FLIXER_AI_FORCE_GPU_DETECTED", "1")
    app = create_app(_make_settings(tmp_path))

    def fake_pip(self: GpuLibsManager) -> None:
        self.gpu_libs_dir.mkdir(parents=True, exist_ok=True)
        (self.gpu_libs_dir / "dummy.py").write_text("OK = True\n", encoding="utf-8")

    monkeypatch.setattr(GpuLibsManager, "_run_pip_install", fake_pip)

    import asyncio

    async def run_install() -> None:
        await app.state.gpu_libs.start_install()
        for _ in range(50):
            if app.state.gpu_libs.is_installed():
                break
            await asyncio.sleep(0.02)

    asyncio.run(run_install())

    assert app.state.gpu_libs.is_installed() is True
    assert app.state.gpu_libs.is_ai_allowed() is True
    st = app.state.gpu_libs.status()
    assert st["status"] == "ready"
    assert st["progress"] == 100
