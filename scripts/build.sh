#!/usr/bin/env bash
set -euo pipefail
: "${EDGE_LLM_DIR:?Set EDGE_LLM_DIR to compatible source}"
BUILD_DIR="${BUILD_DIR:-$EDGE_LLM_DIR/build-orin}"
VENV_PATH="${VENV_PATH:-$HOME/edgellm-server}"
source "$VENV_PATH/bin/activate"
export PATH="/usr/local/cuda/bin:$PATH"
cmake -S "$EDGE_LLM_DIR" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release -DEMBEDDED_TARGET=jetson-orin \
  -DCUDA_CTK_VERSION=12.6 -DCMAKE_CUDA_ARCHITECTURES=87 \
  -DENABLE_CUTE_DSL=fmha -DTRT_PACKAGE_DIR=/usr \
  -DBUILD_PYTHON_BINDINGS=ON \
  -DPython_EXECUTABLE="$(which python)" \
  -DPython3_EXECUTABLE="$(which python)" \
  -Dpybind11_DIR="$(python -c 'import pybind11; print(pybind11.get_cmake_dir())')"
cmake --build "$BUILD_DIR" --target NvInfer_edgellm_plugin _edgellm_runtime --parallel "${JOBS:-2}"
test -f "$BUILD_DIR/libNvInfer_edgellm_plugin.so"
sha256sum "$BUILD_DIR/libNvInfer_edgellm_plugin.so"
find "$BUILD_DIR/pybind" -name '*_edgellm_runtime*.so'
echo "For additional upstream examples/benchmark targets, build using the upstream documented targets."
