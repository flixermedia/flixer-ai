#!/usr/bin/env bash
# Builds flixer-ai_<version>_<arch>.deb with an isolated Python virtualenv.
# Usage: ./deploy/deb/build-deb.sh <version> <amd64|arm64> [output_dir]
set -euo pipefail

VERSION="${1:?Usage: $0 <version> <amd64|arm64> [output_dir]}"
ARCH="${2:?Usage: $0 <version> <amd64|arm64> [output_dir]}"
OUT_DIR="${3:-dist-deb}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT

PKG_DIR="$STAGE/flixer-ai_${VERSION}_${ARCH}"
mkdir -p "$PKG_DIR/DEBIAN" "$PKG_DIR/opt/flixer/ai" "$PKG_DIR/lib/systemd/system"

cp -a "$ROOT/pyproject.toml" "$ROOT/VERSION" "$ROOT/src" "$PKG_DIR/opt/flixer/ai/"

cat <<EOF >"$PKG_DIR/lib/systemd/system/flixer-ai.service"
[Unit]
Description=Flixer AI Recommendations Service
After=network.target flixer-secrets.service flixer-logger.service flixer-api.service
Wants=flixer-secrets.service flixer-logger.service flixer-api.service

[Service]
Type=simple
User=flixer
Group=flixer
WorkingDirectory=/opt/flixer/ai
Environment=PORT=8094
Environment=APP_VERSION=${VERSION}
Environment=DATA_DIR=/var/lib/flixer
Environment=MODELS_DIR=/var/lib/flixer/ai/models
Environment=FLIXER_INTERNAL_TOKEN_FILE=/run/flixer-secrets/app-secret
EnvironmentFile=-/etc/flixer/flixer.env
ExecStart=/opt/flixer/ai/venv/bin/uvicorn flixer_ai.main:app --host 127.0.0.1 --port 8094
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

cat <<EOF >"$PKG_DIR/DEBIAN/control"
Package: flixer-ai
Version: ${VERSION}
Section: video
Priority: optional
Architecture: ${ARCH}
Maintainer: Flixer Media <hello@flixer.dev>
Depends: python3 (>= 3.11), python3-venv, python3-pip, ffmpeg, libsndfile1
Description: Flixer AI recommendations and metadata service (optional)
EOF

cat <<'EOF' >"$PKG_DIR/DEBIAN/postinst"
#!/bin/sh
set -e
if ! getent group flixer >/dev/null 2>&1; then groupadd --system flixer; fi
if ! getent passwd flixer >/dev/null 2>&1; then useradd --system --gid flixer --home-dir /var/lib/flixer --shell /usr/sbin/nologin flixer; fi
python3 -m venv /opt/flixer/ai/venv
/opt/flixer/ai/venv/bin/pip install --no-cache-dir --prefer-binary "/opt/flixer/ai[karaoke,lyrics]"
chown -R flixer:flixer /opt/flixer/ai
systemctl daemon-reload || true
EOF
chmod 0755 "$PKG_DIR/DEBIAN/postinst"

mkdir -p "$OUT_DIR"
dpkg-deb --build --root-owner-group "$PKG_DIR" "$OUT_DIR/flixer-ai_${VERSION}_${ARCH}.deb"
