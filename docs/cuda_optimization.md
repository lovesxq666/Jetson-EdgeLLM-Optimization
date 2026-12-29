# CUDA optimization

## Hardware-aware bottleneck analysis

The batch-one Qwen AWQ inference path performs repeated weight-only INT4 matrix-vector products. GPU profiling identified these kernels as a major share of GPU kernel time. Their low arithmetic intensity and different projection shapes motivate memory and launch-configuration tuning rather than a generic GEMM replacement.

An earlier FP16 LM-head experiment used warp reductions and vectorized half2 loads; see `kernels/fp16_gemv` and the standalone TensorRT plugin. Four-group controls with low-memory builder and default builder separate builder effects from plugin effects. They are independent of the final INT4 dispatch.

## INT4 development stages

| Stage | Objective |
|---|---|
| V0 | Official kernel and packed-weight layout reference |
| V1 | Synchronization/reduction experiment and paired numerical check |
| V2 | Block-size tuning (64, 128, 256, 512 candidates) |
| V3 | Shape-dependent accumulation variants A/B/C/D/V0 |
| V4a, V4b | Instruction schedule and fusion ablations; retained as experiments, not indiscriminately deployed |
| V5 | Unified, shape-specialized dispatch |
| V6–V8 | Plugin integration, controlled E2E and accuracy validation |

The final V5 implementation retains the original kernel as fallback. Only when M=1 and group size=128 does it select the four specialized paths:

| Path | N | K | Selected V3 variant |
|---|---:|---:|---|
| gate/up | 11008 | 2048 | B, block 256 |
| down | 2048 | 11008 | V0, block 512 |
| Q/O | 2048 | 2048 | C, block 128 |
| K/V | 256 | 2048 | A, block 128 |

See `kernels/int4_gemv/int4WoQGemvCuda_dispatch.cu` and `patches/int4_dispatch.patch`. Its source hash is preserved from the validated V5 experiment. The upstream NVIDIA and MIT notices remain in the derived source. The separate patch makes the modifications visible without needing to vendor the entire framework.

## Numerical checks and interpretation

The standalone harness packs logical signed INT4 weights into the official layout, compares output to a reference and reports error and effective bandwidth. The paired comparison validates matching selected V3/dispatch outputs for tested seeds; it does not mean a new end-to-end model is exactly identical to the original. V4 fusion candidates were not selected when no further reliable gain was observed. Final performance should be judged using V7 same-engine measurements, not the standalone estimate.

### Compile the standalone experiments

For synthetic FP16 benchmarks (SM 87, CUDA and cuBLAS required):

```bash
mkdir -p out
for name in gemv_baseline gemv_warp gemv_half2; do
  /usr/local/cuda/bin/nvcc -O3 -arch=sm_87 kernels/fp16_gemv/$name.cu -lcublas -o out/$name
  ./out/$name
done
```

For INT4, run `bash scripts/benchmark_kernel.sh` after exporting `EDGE_LLM_DIR`. The helper compiles against upstream headers and the supplied kernel source; it must be checked on the device. For real-weight FP16 experiments, `gemv_real_weight.cu` and `fp16_plugin/tests/test_engine.py` require the separately extracted FP16 weight file (not included); the test script expects the original relative directory layout. These are archival research branches and not required for running the deployed INT4 VLM.

The CUDA patch can be applied to a clean compatible source snapshot with `scripts/apply_patches.sh`; see [deployment](deployment.md).
