<div align="center">

<img src="https://raw.githubusercontent.com/flixermedia/flixer/main/resources/logo/flixer-logo.png" alt="Flixer logo" width="112" />

# Flixer AI

**Optional self-hosted recommendations for Flixer.**

[Flixer](https://github.com/flixermedia/flixer) · [Documentation](https://docs.flixer.dev) · [Report an issue](https://github.com/flixermedia/flixer-ai/issues)

</div>

---

> [!WARNING]
> **Under active development.** Flixer components and integration contracts may change. Review release notes before upgrading production installations.

> [!NOTE]
> **Role in Flixer:** Optional recommendation service using TF-IDF and ONNX embedding models over watch history, favorites, and media metadata. It does not store user data. For a full deployment, start with [Flixer](https://github.com/flixermedia/flixer).

## Features

- **Adaptive profiles:** `classic` (zero-model TF-IDF), `micro`, `mini`, or `auto` based on available memory.
- **Stateless:** Reads fresh data from the core Flixer API; caches models under `${DATA_DIR}/ai/models`.
- **Dashboard-managed:** Configure runtime profile, model downloads, and Sentry reporting under **Admin > Settings > AI**.

## Getting started

### Run with Flixer

Enable the opt-in Compose profile from your Flixer deployment directory:

```bash
docker compose --profile ai up -d
```

The service is only reachable on the internal Compose network at `http://ai:8094`. Signed-in clients call the core API (`POST /api/recommendations` and `POST /api/recommendations/similar/{itemId}`), which forwards requests here.

### Local development

Requires Python 3.12+:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
uvicorn flixer_ai.main:app --reload --port 8094
pytest
```

Set `FLIXER_URL` and `FLIXER_INTERNAL_TOKEN` (or `FLIXER_INTERNAL_TOKEN_FILE`) before calling `/v1/recommend` or `/v1/similar`. Set `FLIXER_DEVELOPMENT_BUILD=true` to append `-dev` to the reported version.

## Configuration

| Variable | Default | Description |
| --- | --- | --- |
| `PORT` | `8094` | HTTP listen port. |
| `DATA_DIR` | `/data` | Persistent Flixer data mount. |
| `MODELS_DIR` | `${DATA_DIR}/ai/models` | ONNX model cache override. |
| `AI_ENABLED` | `false` | Fallback enable flag when Flixer settings cannot be loaded. |
| `RECOMMENDER_PROFILE` | `auto` | `auto`, `classic`, `micro`, or `mini`. |
| `ALLOW_DOWNLOADS` | `true` | Allow first-use model downloads. |
| `FLIXER_URL` | `http://flixer:8080` | Core Flixer API origin. |
| `FLIXER_INTERNAL_TOKEN` | unset | Shared Flixer app secret for service auth. |
| `FLIXER_INTERNAL_TOKEN_FILE` | `/run/flixer-secrets/app-secret` | File containing the shared secret. |
| `SENTRY_ENVIRONMENT` | `production` | Sentry environment label. |

Flixer admin settings override environment defaults when the API is reachable. `auto` selects `mini` (≥ 1.2 GiB RAM), `micro` (≥ 512 MiB), or `classic`, falling back to smaller profiles if a model cannot be loaded.

## API

| Route | Function |
| --- | --- |
| `GET /healthz` | Unauthenticated liveness check. |
| `GET /status` | Active profile and model-loading state. |
| `POST /v1/recommend` | Personalized recommendations (requires `X-Flixer-Internal-Token`). |
| `POST /v1/similar` | Similar titles (requires `X-Flixer-Internal-Token`). |

When Flixer is paired with Flixer Logger, AI enrolls automatically over HTTPS, loopback HTTP, or `FLIXER_LOGGER_CONTROL_SOCKET` (or via `/run/flixer-logger/ai.json`) and exports trace-correlated inference events.

## Ecosystem

Part of the [Flixer](https://github.com/flixermedia/flixer) platform. See the [ecosystem guide](https://docs.flixer.dev/ecosystem) for all services.

## Contributing

Bug reports, pull requests, and documentation improvements are welcome. Open an [issue](https://github.com/flixermedia/flixer-ai/issues) or submit a pull request.

## Licence

Check the applicable licence for this component before redistributing it.

---

<div align="center">

**Your media. Your server. Your rules.**

</div>
