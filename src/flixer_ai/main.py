from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import secrets
import tempfile
import time
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from fastapi import Body, Depends, FastAPI, Header, HTTPException, Request, Response, WebSocket, WebSocketDisconnect, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import Field

from .activity import activity_feed
from .config import Settings
from .gpu_libs import GpuLibsManager
from .flixer_client import FlixerClient, secure_control_url, signature
from .karaoke import KaraokeManager
from .lyrics_sync import LyricsSyncService
from .model_manager import ProfileManager
from .monitoring import flush as flush_monitoring, initialize as initialize_monitoring, load_configuration as load_monitoring
from .log_context import LogContextMiddleware
from .logger_export import start_logger, stop_logger
from .logger_enrollment import run as enroll_logger
from .profiles import ProfileError
from .radio_continuity import RadioContinuityEngine
from .radio_dj import RadioDjGenerator
from .radio_tts import RadioTtsEngine
from .recommendation_cache import RecommendationCache, RecommendationRefreshRateLimited
from .schemas import (
    CamelModel,
    KaraokeSeparateRequest,
    KaraokeStatusResponse,
    LyricsAutoSyncJobResponse,
    LyricsAutoSyncRequest,
    MediaItem,
    RadioDjScriptRequest,
    RadioDjScriptResponse,
    RadioNextTracksRequest,
    RadioNextTracksResponse,
    RadioTtsSynthesizeRequest,
    RecommendRequest,
    RecommendationFilters,
    RecommendationResponse,
    SimilarRequest,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logger = logging.getLogger("flixer_ai")

initialize_monitoring()

MAX_ADMIN_CLOCK_SKEW_SECONDS = 300
RUNTIME_CONFIGURATION_RETRY_SECONDS = 10


def recommendation_scope(filters: RecommendationFilters | None) -> str:
    types = {media_type.casefold() for media_type in (filters.types if filters else []) or []}
    if types and types <= {"album", "track"}:
        return "music"
    if types and types <= {"movie", "series", "episode", "video"}:
        return "movies"
    return "general"


class AdminConfiguration(CamelModel):
    enabled: bool
    profile: Literal["auto", "classic", "micro", "mini"]
    allow_downloads: bool
    cache_refresh_interval_minutes: int = Field(default=10, ge=1, le=1440)
    karaoke_enabled: bool | None = None
    karaoke_model: str | None = None
    karaoke_cache_max_gb: float | None = Field(default=None, ge=0.1, le=500)
    karaoke_stem_format: Literal["opus", "m4a", "mp3"] | None = None
    lyrics_sync_enabled: bool = True
    lyrics_sync_model: Literal["tiny", "base", "small", "medium", "large-v3"] = "base"
    lyrics_sync_compute_type: Literal["auto", "float16", "int8"] = "auto"
    lyrics_sync_idle_unload_seconds: int = Field(default=0, ge=0, le=86400)
    radio_dj_idle_unload_seconds: int = Field(default=300, ge=0, le=86400)
    compute_mode: Literal["auto", "gpu", "cpu"] = "auto"
    gpu_device_index: int | None = Field(default=None, ge=0, le=64)
    cpu_threads: int = Field(default=0, ge=0, le=512)
    cuda_version: Literal["auto", "cu121", "cu124", "cu126", "cu128", "latest"] = "auto"


async def load_runtime_configuration(client: FlixerClient) -> AdminConfiguration:
    config = await client.runtime_configuration()
    profile = config.get("profile")
    enabled = config.get("enabled")
    downloads = config.get("allowDownloads")
    refresh_interval = config.get("cacheRefreshIntervalMinutes", 10)
    if (
        not isinstance(profile, str)
        or profile not in {"auto", "classic", "micro", "mini"}
        or not isinstance(enabled, bool)
        or not isinstance(downloads, bool)
        or not isinstance(refresh_interval, int)
        or isinstance(refresh_interval, bool)
        or not 1 <= refresh_interval <= 1440
    ):
        raise RuntimeError("Flixer returned invalid AI runtime settings.")
    karaoke_enabled = config.get("karaokeEnabled")
    karaoke_model = config.get("karaokeModel")
    karaoke_cache_max_gb = config.get("karaokeCacheMaxGb")
    karaoke_stem_format = config.get("karaokeStemFormat")
    lyrics_sync_enabled = config.get("lyricsSyncEnabled")
    lyrics_sync_model = config.get("lyricsSyncModel")
    lyrics_sync_compute_type = config.get("lyricsSyncComputeType")
    lyrics_sync_idle_unload_seconds = config.get("lyricsSyncIdleUnloadSeconds")
    radio_dj_idle_unload_seconds = config.get("radioDjIdleUnloadSeconds")
    compute_mode = config.get("computeMode")
    gpu_device_index = config.get("gpuDeviceIndex")
    cpu_threads = config.get("cpuThreads")
    cuda_version = config.get("cudaVersion")
    return AdminConfiguration(
        enabled=enabled,
        profile=profile,
        allow_downloads=downloads,
        cache_refresh_interval_minutes=refresh_interval,
        karaoke_enabled=karaoke_enabled if isinstance(karaoke_enabled, bool) else None,
        karaoke_model=karaoke_model.strip() if isinstance(karaoke_model, str) and karaoke_model.strip() else None,
        karaoke_cache_max_gb=float(karaoke_cache_max_gb) if isinstance(karaoke_cache_max_gb, (int, float)) and not isinstance(karaoke_cache_max_gb, bool) and karaoke_cache_max_gb >= 0.1 else None,
        karaoke_stem_format=karaoke_stem_format if isinstance(karaoke_stem_format, str) and karaoke_stem_format in {"opus", "m4a", "mp3"} else None,
        lyrics_sync_enabled=lyrics_sync_enabled if isinstance(lyrics_sync_enabled, bool) else True,
        lyrics_sync_model=lyrics_sync_model if isinstance(lyrics_sync_model, str) and lyrics_sync_model in {"tiny", "base", "small", "medium", "large-v3"} else "base",
        lyrics_sync_compute_type=lyrics_sync_compute_type if isinstance(lyrics_sync_compute_type, str) and lyrics_sync_compute_type in {"auto", "float16", "int8"} else "auto",
        lyrics_sync_idle_unload_seconds=lyrics_sync_idle_unload_seconds if isinstance(lyrics_sync_idle_unload_seconds, int) and not isinstance(lyrics_sync_idle_unload_seconds, bool) and lyrics_sync_idle_unload_seconds >= 0 else 0,
        radio_dj_idle_unload_seconds=radio_dj_idle_unload_seconds if isinstance(radio_dj_idle_unload_seconds, int) and not isinstance(radio_dj_idle_unload_seconds, bool) and radio_dj_idle_unload_seconds >= 0 else 300,
        compute_mode=compute_mode if isinstance(compute_mode, str) and compute_mode in {"auto", "gpu", "cpu"} else "auto",
        gpu_device_index=gpu_device_index if isinstance(gpu_device_index, int) and not isinstance(gpu_device_index, bool) and gpu_device_index >= 0 else None,
        cpu_threads=cpu_threads if isinstance(cpu_threads, int) and not isinstance(cpu_threads, bool) and cpu_threads >= 0 else 0,
        cuda_version=cuda_version if isinstance(cuda_version, str) and cuda_version in {"auto", "cu121", "cu124", "cu126", "cu128", "latest"} else "auto",
    )


async def retry_runtime_configuration(app: FastAPI, client: FlixerClient, generation: int) -> None:
    cache_needs_clear = False
    while True:
        await asyncio.sleep(RUNTIME_CONFIGURATION_RETRY_SECONDS)
        try:
            config = await load_runtime_configuration(client)
            async with app.state.runtime_configuration_lock:
                if app.state.runtime_configuration_generation != generation:
                    return
                manager: ProfileManager = app.state.profile_manager
                if (manager.settings.enabled != config.enabled or manager.requested_profile != config.profile
                    or manager.settings.allow_downloads != config.allow_downloads):
                    await manager.configure(config.enabled, config.profile, config.allow_downloads)
                    app.state.settings = manager.settings
                    cache_needs_clear = True
                if cache_needs_clear:
                    await app.state.recommendation_cache.clear(client)
                    cache_needs_clear = False
                app.state.recommendation_cache.set_refresh_interval(config.cache_refresh_interval_minutes)
                app.state.settings = manager.settings
            logger.info("Loaded runtime AI configuration from Flixer after retry.")
            return
        except RuntimeError as error:
            logger.warning("Could not load runtime AI configuration from Flixer; retrying: %s", error)


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def _profile_manager(request: Request) -> ProfileManager:
    return request.app.state.profile_manager


def _flixer_client(request: Request) -> FlixerClient:
    return request.app.state.flixer_client


def _radio_continuity(request: Request) -> RadioContinuityEngine:
    return request.app.state.radio_continuity


def _radio_dj(request: Request) -> RadioDjGenerator:
    return request.app.state.radio_dj


def _radio_tts(request: Request) -> RadioTtsEngine:
    return request.app.state.radio_tts


def _recommendation_cache(request: Request) -> RecommendationCache:
    return request.app.state.recommendation_cache


def _karaoke_manager(request: Request) -> KaraokeManager:
    return request.app.state.karaoke_manager


def _lyrics_sync(request: Request) -> LyricsSyncService:
    return request.app.state.lyrics_sync


def _apply_compute_configuration(app: FastAPI, config: AdminConfiguration) -> None:
    app.state.gpu_libs.configure_compute(config.compute_mode, config.gpu_device_index, config.cpu_threads, config.cuda_version)
    os.environ["FLIXER_AI_COMPUTE_MODE"] = config.compute_mode
    if config.compute_mode == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif config.gpu_device_index is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(config.gpu_device_index)
    else:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    if config.cpu_threads > 0:
        os.environ["OMP_NUM_THREADS"] = str(config.cpu_threads)
        os.environ["MKL_NUM_THREADS"] = str(config.cpu_threads)
    else:
        os.environ.pop("OMP_NUM_THREADS", None)
        os.environ.pop("MKL_NUM_THREADS", None)


def _apply_karaoke_configuration(app: FastAPI, config: AdminConfiguration) -> None:
    settings: Settings = app.state.settings
    karaoke: KaraokeManager = app.state.karaoke_manager
    karaoke.configure(
        enabled=config.enabled and (config.karaoke_enabled if config.karaoke_enabled is not None else settings.karaoke_enabled),
        model_name=config.karaoke_model or settings.karaoke_model,
        cache_max_bytes=int(config.karaoke_cache_max_gb * 1024 * 1024 * 1024) if config.karaoke_cache_max_gb is not None else settings.karaoke_cache_max_bytes,
        allow_downloads=config.allow_downloads,
        stem_format=config.karaoke_stem_format or settings.karaoke_stem_format,
    )


def _apply_lyrics_and_radio_configuration(app: FastAPI, config: AdminConfiguration) -> None:
    app.state.lyrics_sync.configure(
        enabled=config.enabled and config.lyrics_sync_enabled,
        model_name=config.lyrics_sync_model,
        compute_type=config.lyrics_sync_compute_type,
        idle_unload_seconds=config.lyrics_sync_idle_unload_seconds,
    )
    app.state.radio_dj.configure(idle_unload_seconds=config.radio_dj_idle_unload_seconds)


async def require_internal_auth(
    settings: Annotated[Settings, Depends(_settings)],
    token: Annotated[str | None, Header(alias="X-Flixer-Internal-Token")] = None,
) -> None:
    expected = settings.internal_token
    if not expected:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="Internal authentication is not configured.")
    if token is None or not secrets.compare_digest(token, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid internal token.")


async def require_signed_admin(
    request: Request,
    settings: Annotated[Settings, Depends(_settings)],
    timestamp: Annotated[str | None, Header(alias="X-Flixer-AI-Timestamp")] = None,
    provided_signature: Annotated[str | None, Header(alias="X-Flixer-AI-Signature")] = None,
) -> None:
    secret = settings.internal_token
    try:
        issued_at = int(timestamp or "")
    except ValueError:
        issued_at = 0
    if not secret or not provided_signature or abs(int(time.time()) - issued_at) > MAX_ADMIN_CLOCK_SKEW_SECONDS:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid AI admin signature.")
    body = await request.body()
    expected = signature(secret, str(issued_at), request.method, request.url.path, body)
    if not secrets.compare_digest(provided_signature, expected):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid AI admin signature.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with AsyncExitStack() as stack:
        settings: Settings = app.state.settings
        monitoring_task = asyncio.create_task(load_monitoring(settings.flixer_url))

        async def stop_monitoring() -> None:
            monitoring_task.cancel()
            try:
                await monitoring_task
            except asyncio.CancelledError:
                pass
            flush_monitoring()

        stack.push_async_callback(stop_monitoring)
        client = FlixerClient(settings)
        stack.push_async_callback(client.close)
        manual_logger_config = Path("/run/flixer-logger/ai.json")
        if not manual_logger_config.exists() and not manual_logger_config.is_symlink() and (settings.logger_control_socket or secure_control_url(settings.flixer_url)):
            try:
                directory = tempfile.TemporaryDirectory(prefix="flixer-ai-logger-")
            except OSError as error:
                logger.warning("Cannot initialize logger enrollment (%s); export is disabled.", type(error).__name__)
                stack.callback(stop_logger, start_logger())
            else:
                stack.callback(directory.cleanup)
                config_path = Path(directory.name) / "config.json"
                stack.callback(stop_logger, start_logger(config_path))
                enrollment = asyncio.create_task(enroll_logger(client, config_path))

                async def stop_enrollment() -> None:
                    enrollment.cancel()
                    try:
                        await enrollment
                    except asyncio.CancelledError:
                        pass

                stack.push_async_callback(stop_enrollment)
        else:
            stack.callback(stop_logger, start_logger())
        retry_configuration = False
        try:
            config = await load_runtime_configuration(client)
            settings = replace(settings, enabled=config.enabled, recommender_profile=config.profile, allow_downloads=config.allow_downloads)
            app.state.settings = settings
            app.state.recommendation_cache.set_refresh_interval(config.cache_refresh_interval_minutes)
            _apply_karaoke_configuration(app, config)
            _apply_lyrics_and_radio_configuration(app, config)
            _apply_compute_configuration(app, config)
            if app.state.gpu_libs.gpu_detected() and app.state.gpu_libs.is_installed() and config.compute_mode != "cpu":
                from .gpu_libs import resolve_cuda_tag
                desired_tag = resolve_cuda_tag(config.cuda_version)
                if app.state.gpu_libs.installed_cuda_version() != desired_tag:
                    await app.state.gpu_libs.start_install(config.cuda_version, force=True)
            logger.info("Loaded runtime AI configuration from Flixer.")
        except RuntimeError as error:
            retry_configuration = True
            logger.warning("Could not load runtime AI configuration from Flixer; using environment defaults and retrying: %s", error)
        profile_manager = ProfileManager(settings)
        app.state.profile_manager = profile_manager
        app.state.flixer_client = client
        profile_manager.start()
        stack.push_async_callback(profile_manager.stop)
        stack.push_async_callback(app.state.recommendation_cache.close)
        if retry_configuration:
            configuration_task = asyncio.create_task(retry_runtime_configuration(app, client, app.state.runtime_configuration_generation))

            async def stop_configuration_retry() -> None:
                configuration_task.cancel()
                try:
                    await configuration_task
                except asyncio.CancelledError:
                    pass

            stack.push_async_callback(stop_configuration_retry)
        yield


def create_app(settings: Settings | None = None) -> FastAPI:
    app_version = os.environ.get("APP_VERSION", "").strip()
    installed_version = app_version if app_version and app_version != "0.1.0" else version("flixer-ai")
    runtime_version = f"{installed_version}-dev" if os.environ.get("FLIXER_DEVELOPMENT_BUILD") == "true" else installed_version
    app = FastAPI(title="Flixer AI", version=runtime_version, lifespan=lifespan)

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException):
        code = f"http_{exc.status_code}"
        if exc.status_code == status.HTTP_401_UNAUTHORIZED:
            code = "unauthorized"
        elif exc.status_code == status.HTTP_403_FORBIDDEN:
            code = "forbidden"
        elif exc.status_code == status.HTTP_404_NOT_FOUND:
            code = "not_found"
        elif exc.status_code == status.HTTP_429_TOO_MANY_REQUESTS:
            code = "rate_limited"
        elif exc.status_code == status.HTTP_503_SERVICE_UNAVAILABLE:
            code = "service_unavailable"
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": code, "message": str(exc.detail), "details": None}},
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(_request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"error": {"code": "validation_error", "message": "Request validation failed", "details": exc.errors()}},
        )

    @app.middleware("http")
    async def envelope_middleware(request: Request, call_next):
        response = await call_next(request)
        if (
            200 <= response.status_code < 300
            and request.url.path != "/openapi.json"
            and (response.headers.get("content-type") or "").startswith("application/json")
        ):
            chunks: list[bytes] = []
            async for chunk in response.body_iterator:
                chunks.append(chunk)
            raw = b"".join(chunks)
            try:
                parsed = json.loads(raw) if raw else None
            except ValueError:
                parsed = None
            if isinstance(parsed, dict) and (
                ("data" in parsed and set(parsed.keys()).issubset({"data", "meta"}))
                or (isinstance(parsed.get("error"), dict) and "code" in parsed["error"])
            ):
                body_bytes = raw
            else:
                body_bytes = json.dumps({"data": parsed}).encode("utf-8")
            headers = dict(response.headers)
            headers.pop("content-length", None)
            return Response(
                content=body_bytes,
                status_code=response.status_code,
                headers=headers,
                media_type="application/json",
            )
        return response

    app.add_middleware(LogContextMiddleware)
    app.state.settings = settings or Settings.from_env()
    app.state.gpu_libs = GpuLibsManager(app.state.settings.data_dir)
    app.state.recommendation_cache = RecommendationCache()
    app.state.radio_continuity = RadioContinuityEngine()
    app.state.radio_dj = RadioDjGenerator(app.state.settings.models_dir)
    app.state.radio_tts = RadioTtsEngine(app.state.settings.models_dir)
    app.state.karaoke_manager = KaraokeManager(
        app.state.settings.karaoke_dir or (app.state.settings.data_dir / "ai" / "karaoke"),
        app.state.settings.models_dir,
        enabled=app.state.settings.enabled and app.state.settings.karaoke_enabled,
        model_name=app.state.settings.karaoke_model,
        cache_max_bytes=app.state.settings.karaoke_cache_max_bytes,
        stem_format=app.state.settings.karaoke_stem_format,
        allow_downloads=app.state.settings.allow_downloads,
    )
    app.state.lyrics_sync = LyricsSyncService()
    app.state.runtime_configuration_lock = asyncio.Lock()
    app.state.runtime_configuration_generation = 0

    @app.get("/healthz")
    async def healthz(manager: Annotated[ProfileManager, Depends(_profile_manager)]):
        return {
            "status": "ok",
            "version": runtime_version,
            "activeProfile": manager.active_profile.name,
            "modelReady": manager.model_manager.model_ready,
        }

    @app.get("/api/v1/status")
    async def get_status(manager: Annotated[ProfileManager, Depends(_profile_manager)]):
        return manager.status

    @app.get("/api/v1/admin/status", dependencies=[Depends(require_signed_admin)])
    async def admin_status(
        manager: Annotated[ProfileManager, Depends(_profile_manager)],
        recommendation_cache: Annotated[RecommendationCache, Depends(_recommendation_cache)],
        radio_dj: Annotated[RadioDjGenerator, Depends(_radio_dj)],
        radio_tts: Annotated[RadioTtsEngine, Depends(_radio_tts)],
        karaoke: Annotated[KaraokeManager, Depends(_karaoke_manager)],
        lyrics_sync: Annotated[LyricsSyncService, Depends(_lyrics_sync)],
    ):
        return {
            **manager.status,
            "recommendationCache": recommendation_cache.status,
            "radioDj": radio_dj.status,
            "radioTts": radio_tts.status,
            "karaoke": karaoke.status,
            "lyricsSync": lyrics_sync.status,
            "gpu": app.state.gpu_libs.status(),
        }

    @app.get("/api/v1/admin/gpu/status", dependencies=[Depends(require_signed_admin)])
    async def admin_gpu_status():
        return app.state.gpu_libs.status()

    @app.post("/api/v1/admin/gpu/install", dependencies=[Depends(require_signed_admin)])
    async def admin_gpu_install():
        return await app.state.gpu_libs.start_install()

    @app.get("/api/v1/admin/events", dependencies=[Depends(require_signed_admin)])
    async def admin_events():
        return {"items": activity_feed.read()}

    @app.put("/api/v1/admin/config", dependencies=[Depends(require_signed_admin)])
    async def update_admin_configuration(
        config: Annotated[AdminConfiguration, Body()],
        manager: Annotated[ProfileManager, Depends(_profile_manager)],
        recommendation_cache: Annotated[RecommendationCache, Depends(_recommendation_cache)],
        client: Annotated[FlixerClient, Depends(_flixer_client)],
    ):
        async with app.state.runtime_configuration_lock:
            app.state.runtime_configuration_generation += 1
            profile_configuration_changed = (
                manager.settings.enabled != config.enabled
                or manager.requested_profile != config.profile
                or manager.settings.allow_downloads != config.allow_downloads
            )
            if profile_configuration_changed:
                await manager.configure(config.enabled, config.profile, config.allow_downloads)
                await recommendation_cache.clear(client)
            recommendation_cache.set_refresh_interval(config.cache_refresh_interval_minutes)
            app.state.settings = manager.settings
            _apply_karaoke_configuration(app, config)
            _apply_lyrics_and_radio_configuration(app, config)
            _apply_compute_configuration(app, config)
            if app.state.gpu_libs.gpu_detected() and app.state.gpu_libs.is_installed() and config.compute_mode != "cpu":
                from .gpu_libs import resolve_cuda_tag
                desired_tag = resolve_cuda_tag(config.cuda_version)
                if app.state.gpu_libs.installed_cuda_version() != desired_tag:
                    await app.state.gpu_libs.start_install(config.cuda_version, force=True)
        return {
            "accepted": True,
            "status": manager.status,
            "recommendationCache": recommendation_cache.status,
            "karaoke": app.state.karaoke_manager.status,
            "lyricsSync": app.state.lyrics_sync.status,
            "radioDj": app.state.radio_dj.status,
        }

    @app.delete("/api/v1/admin/recommendations/cache", dependencies=[Depends(require_signed_admin)])
    async def clear_recommendations_cache(
        recommendation_cache: Annotated[RecommendationCache, Depends(_recommendation_cache)],
        client: Annotated[FlixerClient, Depends(_flixer_client)],
    ):
        await recommendation_cache.clear(client)
        return {"cleared": True, "recommendationCache": recommendation_cache.status}

    @app.post("/api/v1/admin/jobs/retry", dependencies=[Depends(require_signed_admin)])
    async def retry_model(
        _: Annotated[dict[str, object], Body()],
        manager: Annotated[ProfileManager, Depends(_profile_manager)],
        recommendation_cache: Annotated[RecommendationCache, Depends(_recommendation_cache)],
        client: Annotated[FlixerClient, Depends(_flixer_client)],
    ):
        try:
            await manager.retry()
        except ValueError as error:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(error)) from error
        await recommendation_cache.clear(client)
        return {"accepted": True, "status": manager.status}

    @app.post("/api/v1/admin/models/download", dependencies=[Depends(require_signed_admin)])
    async def download_model(
        payload: Annotated[dict[str, str], Body()],
        manager: Annotated[ProfileManager, Depends(_profile_manager)],
        radio_dj: Annotated[RadioDjGenerator, Depends(_radio_dj)],
        karaoke: Annotated[KaraokeManager, Depends(_karaoke_manager)],
        lyrics_sync: Annotated[LyricsSyncService, Depends(_lyrics_sync)],
    ):
        target = (payload.get("target") or "").strip()
        try:
            if target == "radio_dj":
                await asyncio.to_thread(radio_dj.download_model)
            elif target == "karaoke":
                await asyncio.to_thread(karaoke._get_separator, karaoke.models_dir)
            elif target == "lyrics_sync":
                await asyncio.to_thread(lyrics_sync._get_model)
            elif target == "recommender":
                await manager.retry()
            else:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Unsupported model target.")
        except HTTPException:
            raise
        except ValueError as error:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(error)) from error
        except Exception as error:
            logger.warning("Failed to download/load model '%s': %s", target, error)
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)) from error
        return {"accepted": True, "target": target}

    async def generate_recommendations(
        user_id: UUID,
        limit: int,
        filters: RecommendationFilters | None,
        manager: ProfileManager,
        client: FlixerClient,
    ) -> RecommendationResponse:
        try:
            context = await client.recommendation_context(user_id)
        except RuntimeError as error:
            logger.warning("Could not load recommendation context for user %s: %s", user_id, error)
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Could not load recommendation data from Flixer.") from error

        profile = manager.active_profile
        inference_started = time.monotonic()
        try:
            items = await asyncio.to_thread(
                profile.recommend,
                context.history,
                context.favorites,
                context.candidates,
                limit,
                filters,
                context.feedback,
            )
        except ProfileError as error:
            await manager.use_classic_after_error(error)
            items = await asyncio.to_thread(
                manager.active_profile.recommend,
                context.history,
                context.favorites,
                context.candidates,
                limit,
                filters,
                context.feedback,
            )
        logger.info(
            "Recommendation refresh completed with %d results for user %s.", len(items), user_id,
            extra={"duration_ms": round((time.monotonic() - inference_started) * 1000, 3),
                   "model_profile": manager.active_profile.name, "result_count": len(items)},
        )
        return RecommendationResponse(items=items)

    @app.post("/api/v1/admin/users/{user_id}/recommendations/refresh", dependencies=[Depends(require_signed_admin)])
    async def force_refresh_recommendations(
        user_id: UUID,
        manager: Annotated[ProfileManager, Depends(_profile_manager)],
        client: Annotated[FlixerClient, Depends(_flixer_client)],
        recommendation_cache: Annotated[RecommendationCache, Depends(_recommendation_cache)],
    ):
        if not app.state.gpu_libs.is_ai_allowed():
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="GPU libraries are not installed yet. Install them in Admin > AI.")
        if not manager.settings.enabled:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="AI recommendations are disabled.")

        request = RecommendRequest(
            user_id=user_id,
            limit=20,
            filters=RecommendationFilters(types=["movie", "series", "video"]),
        )
        request_key = hashlib.sha256(request.model_dump_json(exclude={"user_id"}, exclude_none=True).encode("utf-8")).hexdigest()

        async def create() -> RecommendationResponse:
            logger.info("Administrator forced recommendation refresh for user %s.", user_id)
            return await generate_recommendations(user_id, request.limit, request.filters, manager, client)

        try:
            return await recommendation_cache.force_refresh(str(user_id), request_key, create, client, "movies")
        except RuntimeError as error:
            logger.warning("Could not read or store recommendation cache for user %s: %s", user_id, error)
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Could not access the recommendation cache.") from error

    @app.post("/api/v1/recommendations/refresh", dependencies=[Depends(require_internal_auth)], response_model=RecommendationResponse)
    async def refresh_recommendations(
        request: RecommendRequest,
        manager: Annotated[ProfileManager, Depends(_profile_manager)],
        client: Annotated[FlixerClient, Depends(_flixer_client)],
        recommendation_cache: Annotated[RecommendationCache, Depends(_recommendation_cache)],
    ):
        if not app.state.gpu_libs.is_ai_allowed():
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="GPU libraries are not installed yet. Install them in Admin > AI.")
        if not manager.settings.enabled:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="AI recommendations are disabled.")
        request_key = hashlib.sha256(request.model_dump_json(exclude={"user_id"}, exclude_none=True).encode("utf-8")).hexdigest()

        async def create() -> RecommendationResponse:
            return await generate_recommendations(request.user_id, request.limit, request.filters, manager, client)

        try:
            return await recommendation_cache.force_refresh(
                str(request.user_id), request_key, create, client, recommendation_scope(request.filters),
                persist_before=False,
            )
        except RuntimeError as error:
            logger.warning("Could not read or store recommendation cache for user %s: %s", request.user_id, error)
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Could not access the recommendation cache.") from error

    @app.post("/api/v1/recommendations", dependencies=[Depends(require_internal_auth)], response_model=RecommendationResponse)
    async def recommend(
        request: RecommendRequest,
        manager: Annotated[ProfileManager, Depends(_profile_manager)],
        client: Annotated[FlixerClient, Depends(_flixer_client)],
        recommendation_cache: Annotated[RecommendationCache, Depends(_recommendation_cache)],
    ):
        if not app.state.gpu_libs.is_ai_allowed():
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="GPU libraries are not installed yet. Install them in Admin > AI.")
        if not manager.settings.enabled:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="AI recommendations are disabled.")

        async def create_recommendations() -> RecommendationResponse:
            logger.info("Recommendation refresh started for user %s.", request.user_id)
            return await generate_recommendations(request.user_id, request.limit, request.filters, manager, client)

        request_key = hashlib.sha256(request.model_dump_json(exclude={"user_id"}, exclude_none=True).encode("utf-8")).hexdigest()
        try:
            return await recommendation_cache.get_or_create(
                str(request.user_id),
                request_key,
                create_recommendations,
                client,
                recommendation_scope(request.filters),
            )
        except RecommendationRefreshRateLimited as error:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=str(error),
                headers={"Retry-After": str(error.retry_after_seconds)},
            ) from error
        except RuntimeError as error:
            logger.warning("Could not read or store recommendation cache for user %s: %s", request.user_id, error)
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Could not access the recommendation cache.") from error

    @app.post("/api/v1/recommendations/similar", dependencies=[Depends(require_internal_auth)], response_model=RecommendationResponse)
    async def similar(
        request: SimilarRequest,
        manager: Annotated[ProfileManager, Depends(_profile_manager)],
        client: Annotated[FlixerClient, Depends(_flixer_client)],
    ):
        if not app.state.gpu_libs.is_ai_allowed():
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="GPU libraries are not installed yet. Install them in Admin > AI.")
        if not manager.settings.enabled:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="AI recommendations are disabled.")
        logger.info("Similar-title request started.")
        try:
            context = (
                await client.recommendation_context(request.user_id)
                if request.user_id is not None
                else await client.library_context()
            )
        except RuntimeError as error:
            logger.warning("Could not load similar-item context: %s", error)
            raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="Could not load recommendation data from Flixer.") from error

        source = next((item for item in context.candidates if item.id == str(request.item_id)), None)
        if source is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Media item not found.")
        profile = manager.active_profile
        inference_started = time.monotonic()
        try:
            items = await asyncio.to_thread(
                profile.similar,
                source,
                context.candidates,
                request.limit,
                request.filters,
            )
        except ProfileError as error:
            await manager.use_classic_after_error(error)
            items = await asyncio.to_thread(
                manager.active_profile.similar,
                source,
                context.candidates,
                request.limit,
                request.filters,
            )
        logger.info(
            "Similar-title request completed with %d results.", len(items),
            extra={"duration_ms": round((time.monotonic() - inference_started) * 1000, 3),
                   "model_profile": manager.active_profile.name, "result_count": len(items)},
        )
        return RecommendationResponse(items=items)

    @app.post("/api/v1/radio/next-tracks", dependencies=[Depends(require_internal_auth)], response_model=RadioNextTracksResponse)
    async def radio_next_tracks(
        request: RadioNextTracksRequest,
        manager: Annotated[ProfileManager, Depends(_profile_manager)],
        continuity: Annotated[RadioContinuityEngine, Depends(_radio_continuity)],
    ):
        items, model_used = await asyncio.to_thread(
            continuity.rank_next_tracks,
            request.current_track,
            request.recent_tracks,
            request.candidates,
            request.limit,
            manager.active_profile,
            request.avoid_repeat_artist,
            request.target_genre,
        )
        return RadioNextTracksResponse(items=items, model_used=model_used)

    @app.post("/api/v1/radio/dj-script", dependencies=[Depends(require_internal_auth)], response_model=RadioDjScriptResponse)
    async def radio_dj_script(
        request: RadioDjScriptRequest,
        radio_dj: Annotated[RadioDjGenerator, Depends(_radio_dj)],
    ):
        return await radio_dj.generate_script(request)

    @app.get("/api/v1/radio/tts/voices", dependencies=[Depends(require_internal_auth)])
    async def radio_tts_voices(
        radio_tts: Annotated[RadioTtsEngine, Depends(_radio_tts)],
    ):
        return {"items": radio_tts.list_voices()}

    @app.post("/api/v1/radio/tts/synthesize", dependencies=[Depends(require_internal_auth)])
    async def radio_tts_synthesize(
        request: RadioTtsSynthesizeRequest,
        radio_tts: Annotated[RadioTtsEngine, Depends(_radio_tts)],
    ):
        try:
            wav_bytes = await radio_tts.synthesize_wav(
                request.text,
                request.voice_id,
                request.allow_downloads,
            )
        except ValueError as error:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error
        except RuntimeError as error:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)) from error
        return Response(content=wav_bytes, media_type="audio/wav")

    @app.post("/api/v1/karaoke/jobs", dependencies=[Depends(require_internal_auth)], response_model=KaraokeStatusResponse)
    async def karaoke_separate(
        request: KaraokeSeparateRequest,
        karaoke: Annotated[KaraokeManager, Depends(_karaoke_manager)],
        client: Annotated[FlixerClient, Depends(_flixer_client)],
    ):
        if not app.state.gpu_libs.is_ai_allowed():
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="GPU libraries are not installed yet. Install them in Admin > AI.")
        try:
            return await karaoke.prepare(request.item_id, client, start_seconds=request.start_seconds)
        except ValueError as error:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error
        except RuntimeError as error:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)) from error

    @app.get("/api/v1/karaoke/jobs/{item_id}", dependencies=[Depends(require_internal_auth)], response_model=KaraokeStatusResponse)
    async def karaoke_status(
        item_id: str,
        karaoke: Annotated[KaraokeManager, Depends(_karaoke_manager)],
    ):
        try:
            return karaoke.get_status(item_id)
        except ValueError as error:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error

    @app.get("/api/v1/karaoke/jobs/{item_id}/stems/{stem}", dependencies=[Depends(require_internal_auth)])
    async def karaoke_stem(
        item_id: str,
        stem: Literal["vocals", "instrumental"],
        karaoke: Annotated[KaraokeManager, Depends(_karaoke_manager)],
    ):
        try:
            path, media_type = karaoke.stem_path(item_id, stem)
        except ValueError as error:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error
        except FileNotFoundError as error:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(error)) from error
        return FileResponse(path=path, media_type=media_type)

    @app.get("/api/v1/karaoke/jobs/{item_id}/chunks/{chunk_index}/{stem}", dependencies=[Depends(require_internal_auth)])
    async def karaoke_chunk(
        item_id: str,
        chunk_index: int,
        stem: Literal["vocals", "instrumental"],
        karaoke: Annotated[KaraokeManager, Depends(_karaoke_manager)],
    ):
        try:
            path, media_type = karaoke.chunk_path(item_id, chunk_index, stem)
        except ValueError as error:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error
        except FileNotFoundError as error:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(error)) from error
        return FileResponse(path=path, media_type=media_type)

    @app.delete("/api/v1/karaoke/cache", dependencies=[Depends(require_internal_auth)])
    async def karaoke_clear_cache(
        karaoke: Annotated[KaraokeManager, Depends(_karaoke_manager)],
    ):
        removed = await asyncio.to_thread(karaoke.clear_cache)
        return {"cleared": True, "removedTracks": removed}

    @app.post("/api/v1/lyrics/sync", dependencies=[Depends(require_internal_auth)], response_model=LyricsAutoSyncJobResponse)
    async def lyrics_auto_sync(
        request: LyricsAutoSyncRequest,
        lyrics_sync: Annotated[LyricsSyncService, Depends(_lyrics_sync)],
        karaoke: Annotated[KaraokeManager, Depends(_karaoke_manager)],
    ):
        if not app.state.gpu_libs.is_ai_allowed():
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="GPU libraries are not installed yet. Install them in Admin > AI.")
        try:
            return await lyrics_sync.start_auto_sync(
                item_id=request.item_id,
                audio_path=request.audio_path,
                lyrics=request.lyrics,
                mode=request.mode,
                language=request.language,
                karaoke=karaoke,
            )
        except ValueError as error:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(error)) from error
        except RuntimeError as error:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)) from error

    @app.get("/api/v1/lyrics/sync/{item_id}", dependencies=[Depends(require_internal_auth)], response_model=LyricsAutoSyncJobResponse)
    async def lyrics_auto_sync_status(
        item_id: str,
        lyrics_sync: Annotated[LyricsSyncService, Depends(_lyrics_sync)],
    ):
        return lyrics_sync.get_status(item_id)

    @app.websocket("/api/v1/karaoke/ws/{item_id}")
    async def karaoke_ws(websocket: WebSocket, item_id: str):
        settings: Settings = websocket.app.state.settings
        karaoke: KaraokeManager = websocket.app.state.karaoke_manager
        token = websocket.headers.get("x-flixer-internal-token") or websocket.query_params.get("token")
        if not settings.internal_token or not token or not secrets.compare_digest(token, settings.internal_token):
            await websocket.close(code=4401)
            return
        await websocket.accept()
        try:
            async with karaoke.subscribe(item_id) as queue:
                initial = karaoke.get_status(item_id)
                await websocket.send_json({"type": "status", **initial})
                if initial.get("status") in {"ready", "failed"}:
                    return

                async def read_commands() -> None:
                    while True:
                        msg = await websocket.receive_json()
                        if isinstance(msg, dict) and msg.get("type") == "seek":
                            seconds = msg.get("seconds")
                            if isinstance(seconds, (int, float)) and not isinstance(seconds, bool):
                                karaoke.prioritize_seek(item_id, float(seconds))

                reader = asyncio.create_task(read_commands())
                try:
                    while True:
                        payload = await queue.get()
                        await websocket.send_json(payload)
                        if payload.get("status") in {"ready", "failed"}:
                            return
                finally:
                    reader.cancel()
        except (ValueError, WebSocketDisconnect):
            return

    @app.websocket("/api/v1/lyrics/ws/{item_id}")
    async def lyrics_ws(websocket: WebSocket, item_id: str):
        settings: Settings = websocket.app.state.settings
        lyrics_sync: LyricsSyncService = websocket.app.state.lyrics_sync
        token = websocket.headers.get("x-flixer-internal-token") or websocket.query_params.get("token")
        if not settings.internal_token or not token or not secrets.compare_digest(token, settings.internal_token):
            await websocket.close(code=4401)
            return
        await websocket.accept()
        try:
            async with lyrics_sync.subscribe(item_id) as queue:
                initial = lyrics_sync.get_status(item_id)
                await websocket.send_json({"type": "status", **initial})
                if initial.get("status") in {"ready", "failed"}:
                    return
                while True:
                    payload = await queue.get()
                    await websocket.send_json(payload)
                    if payload.get("status") in {"ready", "failed"}:
                        return
        except (ValueError, WebSocketDisconnect):
            return

    @app.websocket("/api/v1/admin/gpu/ws")
    async def gpu_ws(websocket: WebSocket):
        settings: Settings = websocket.app.state.settings
        gpu_libs: GpuLibsManager = websocket.app.state.gpu_libs
        token = websocket.headers.get("x-flixer-internal-token") or websocket.query_params.get("token")
        if not settings.internal_token or not token or not secrets.compare_digest(token, settings.internal_token):
            await websocket.close(code=4401)
            return
        await websocket.accept()
        loop = asyncio.get_running_loop()
        queue = gpu_libs.subscribe(loop)
        try:
            initial = gpu_libs.status()
            await websocket.send_json({"type": "status", **initial})
            while True:
                payload = await queue.get()
                await websocket.send_json({"type": "status", **payload})
        except WebSocketDisconnect:
            return
        finally:
            gpu_libs.unsubscribe(queue)

    @app.websocket("/api/v1/admin/ws")
    async def admin_ws(websocket: WebSocket):
        settings: Settings = websocket.app.state.settings
        gpu_libs: GpuLibsManager = websocket.app.state.gpu_libs
        token = websocket.headers.get("x-flixer-internal-token") or websocket.query_params.get("token")
        if not settings.internal_token or not token or not secrets.compare_digest(token, settings.internal_token):
            await websocket.close(code=4401)
            return
        await websocket.accept()
        loop = asyncio.get_running_loop()
        activity_queue = activity_feed.subscribe(loop)
        gpu_queue = gpu_libs.subscribe(loop)

        def build_snapshot() -> dict[str, Any]:
            manager: ProfileManager = websocket.app.state.profile_manager
            recommendation_cache: RecommendationCache = websocket.app.state.recommendation_cache
            radio_dj: RadioDjGenerator = websocket.app.state.radio_dj
            radio_tts: RadioTtsEngine = websocket.app.state.radio_tts
            karaoke: KaraokeManager = websocket.app.state.karaoke
            lyrics_sync: LyricsSyncService = websocket.app.state.lyrics_sync
            service_status = {
                **manager.status,
                "recommendationCache": recommendation_cache.status,
                "radioDj": radio_dj.status,
                "radioTts": radio_tts.status,
                "karaoke": karaoke.status,
                "lyricsSync": lyrics_sync.status,
                "gpu": gpu_libs.status(),
            }
            return {
                "type": "snapshot",
                "service": service_status,
                "events": activity_feed.read()["events"],
            }

        try:
            await websocket.send_json(build_snapshot())
            while True:
                t1 = asyncio.create_task(activity_queue.get())
                t2 = asyncio.create_task(gpu_queue.get())
                done, pending = await asyncio.wait({t1, t2}, return_when=asyncio.FIRST_COMPLETED)
                for task in pending:
                    task.cancel()
                for task in done:
                    task.result()
                # Coalesce bursts of log/status updates into a single snapshot.
                await asyncio.sleep(0.1)
                while not activity_queue.empty():
                    activity_queue.get_nowait()
                while not gpu_queue.empty():
                    gpu_queue.get_nowait()
                await websocket.send_json(build_snapshot())
        except WebSocketDisconnect:
            return
        finally:
            activity_feed.unsubscribe(activity_queue)
            gpu_libs.unsubscribe(gpu_queue)

    return app


app = create_app()
