#!/usr/bin/env bash
set -euo pipefail
command -v uvx >/dev/null || { echo "Install uv first: https://docs.astral.sh/uv/"; exit 1; }
export DATA_DIR="${DATA_DIR:-$HOME/.open-webui-jetson}"
export OFFLINE_MODE=True HF_HUB_OFFLINE=1 BYPASS_EMBEDDING_AND_RETRIEVAL=True
export ENABLE_TITLE_GENERATION=False ENABLE_TAGS_GENERATION=False
export ENABLE_FOLLOW_UP_GENERATION=False ENABLE_AUTOCOMPLETE_GENERATION=False
exec uvx --python 3.12 open-webui@0.14.3 serve --host 127.0.0.1 --port "${WEBUI_PORT:-8081}"
