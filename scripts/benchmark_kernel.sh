#!/usr/bin/env bash
set -euo pipefail
: "${EDGE_LLM_DIR:?Set EDGE_LLM_DIR for upstream includes}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="${OUT_DIR:-$root/out/kernel}"
mkdir -p "$out"
nvcc="${NVCC:-/usr/local/cuda/bin/nvcc}"
for variant in baseline optimized; do
  if [[ "$variant" == baseline ]]; then kernel="$EDGE_LLM_DIR/cpp/kernels/int4GroupwiseGemmKernels/int4WoQGemvCuda.cu"
    [[ "$(sha256sum "$kernel"|awk '{print $1}')" == 3a55142d894fef9ae50ff8f609d385a7b2fbee9be09d73b69a3ea97fee7e595c ]] || { echo 'Baseline source is not pristine'; exit 1; }
  else kernel="$root/kernels/int4_gemv/int4WoQGemvCuda_dispatch.cu"; fi
  "$nvcc" -std=c++17 -O3 -arch=sm_87 -lineinfo \
    -I "$EDGE_LLM_DIR/cpp" -I "$EDGE_LLM_DIR/cpp/kernels/int4GroupwiseGemmKernels" \
    "$root/kernels/int4_gemv/benchmarks/benchmark_v2.cu" "$kernel" -o "$out/$variant"
done
for pair in '11008 2048' '2048 11008' '2048 2048' '256 2048'; do
  read -r n k <<< "$pair"
  for seed in 42 52 53; do
    for variant in baseline optimized; do
      "$out/$variant" "$n" "$k" "$seed" | tee "$out/${variant}_${n}_${k}_${seed}.log"
    done
  done
done
