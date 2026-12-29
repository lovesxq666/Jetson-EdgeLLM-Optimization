#!/usr/bin/env bash
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
edge="${1:?Usage: apply_patches.sh EDGE_LLM_DIR [int4|vision|all]}"
mode="${2:-all}"
[[ -d "$edge/experimental/server" && -d "$edge/cpp" ]] || { echo "Invalid upstream source tree"; exit 1; }
case "$mode" in int4|vision|all) ;; *) echo "Invalid mode: $mode"; exit 1;; esac
if [[ "$mode" == int4 || "$mode" == all ]]; then
  kernel="$edge/cpp/kernels/int4GroupwiseGemmKernels/int4WoQGemvCuda.cu"
  hash="$(sha256sum "$kernel" | awk '{print $1}')"
  if [[ "$hash" == a8dc522d5053f674a4388bd321f48635fc536d3c8faca4a5df1fb3905612a255 ]]; then
    echo "INT4 already matches optimized source"
    do_int4=0
  else
    [[ "$hash" == 3a55142d894fef9ae50ff8f609d385a7b2fbee9be09d73b69a3ea97fee7e595c ]] || { echo "Upstream kernel fingerprint mismatch: $hash"; exit 1; }
    (cd "$edge" && git apply --check "$repo/patches/int4_dispatch.patch")
    do_int4=1
  fi
fi
if [[ "$mode" == vision || "$mode" == all ]]; then
  server="$edge/experimental/server/engine.py"
  if grep -q 'OPEN_WEBUI_IMAGE_COMPAT' "$server" && grep -q 'OPEN_WEBUI_AUTO_RESIZE' "$server"; then
    echo "Vision patch markers already present — inspect your source"
    do_vision=0
  else
    (cd "$edge" && git apply --check "$repo/patches/webui_vision.patch")
    do_vision=1
  fi
fi
if [[ "${do_int4:-0}" == 1 ]]; then
  (cd "$edge" && git apply "$repo/patches/int4_dispatch.patch")
  echo "INT4 patch applied"
  [[ "$(sha256sum "$kernel"|awk '{print $1}')" == a8dc522d5053f674a4388bd321f48635fc536d3c8faca4a5df1fb3905612a255 ]]
fi
if [[ "${do_vision:-0}" == 1 ]]; then
  (cd "$edge" && git apply "$repo/patches/webui_vision.patch")
  python3 -m py_compile "$server"
  echo "Vision patch applied"
fi
