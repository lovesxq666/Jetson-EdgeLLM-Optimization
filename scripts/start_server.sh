#!/usr/bin/env bash
set -euo pipefail
: "${EDGE_LLM_DIR:?Set EDGE_LLM_DIR}"
: "${LLM_ENGINE_DIR:?Set LLM_ENGINE_DIR}"
: "${MULTIMODAL_ENGINE_DIR:?Set MULTIMODAL_ENGINE_DIR}"
: "${PLUGIN_PATH:?Set PLUGIN_PATH to optimized libNvInfer_edgellm_plugin.so}"
BUILD_DIR="${BUILD_DIR:-$EDGE_LLM_DIR/build-orin}"
VENV_PATH="${VENV_PATH:-$HOME/edgellm-server}"
EDGE_LLM_DIR="$(realpath "$EDGE_LLM_DIR")"
BUILD_DIR="$(realpath "$BUILD_DIR")"
PLUGIN_PATH="$(realpath "$PLUGIN_PATH")"
LLM_ENGINE_DIR="$(realpath "$LLM_ENGINE_DIR")"
MULTIMODAL_ENGINE_DIR="$(realpath "$MULTIMODAL_ENGINE_DIR")"
test -f "$PLUGIN_PATH"
test -f "$LLM_ENGINE_DIR/llm.engine"
test -f "$MULTIMODAL_ENGINE_DIR/visual/visual.engine"
source "$VENV_PATH/bin/activate"
cd "$EDGE_LLM_DIR"
export EDGELLM_PYBIND_DIR="$BUILD_DIR/pybind"
export PYTHONPATH="$BUILD_DIR/pybind:$EDGE_LLM_DIR:$EDGE_LLM_DIR/python:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$(dirname "$PLUGIN_PATH"):$BUILD_DIR:${LD_LIBRARY_PATH:-}"
export EDGELLM_PLUGIN_PATH="$PLUGIN_PATH"
sha256sum "$PLUGIN_PATH"
exec python -m experimental.server \
  --model "$LLM_ENGINE_DIR" --multimodal-engine-dir "$MULTIMODAL_ENGINE_DIR" \
  --max-input-len 1024 --max-batch-size 1 --max-kv-cache-capacity 2048 \
  --host 127.0.0.1 --port "${SERVER_PORT:-8000}"
