# Jetson EdgeLLM Optimization

**Shape-specialized INT4 CUDA GEMV, TensorRT plugin integration, and local multimodal serving on NVIDIA Jetson Orin NX.**

[中文说明](README.zh-CN.md) · [Deployment](docs/deployment.md) · [CUDA optimization](docs/cuda_optimization.md) · [Benchmarks](docs/benchmark.md)

This project is an engineering case study of deploying **Qwen2.5-VL-3B-Instruct-AWQ** on a 16 GB Jetson Orin NX and improving its batch-one decoding path. It includes the actual CUDA kernel variants and final dispatch source, a patch for TensorRT-Edge-LLM, reproducible benchmark helpers, measured results, and a local Open WebUI integration.

## Live Demo

### Text Generation

![Text Generation](demo/text-chat.png)

### Multimodal Understanding

![Multimodal Understanding](demo/vision-chat.png)

## Highlights

- **Profile-driven optimization:** Nsight Systems identified INT4 weight-only GEMV and the FP16 LM head as performance hotspots.
- **Shape-specific CUDA dispatch:** specialize gate/up, down, Q/O and K/V projections with an upstream fallback for other shapes.
- **Controlled A/B evaluation:** use the same serialized LLM engine and weights, replace only the TensorRT plugin, and verify the loaded library.
- **Local VLM service:** bridge the C++ runtime through Python bindings, expose an OpenAI-compatible API, and support Base64 image uploads with bounded automatic resizing.

## System architecture

```mermaid
flowchart TD
    UI["Open WebUI · Mac · :8081"] -->|Chat Completions| T["SSH forwarding · :8000"]
    T --> S["Jetson · experimental.server"]
    S --> P["Python binding · C++ runtime"]
    S --> I["Base64 decode + image resize"]
    I --> V["TensorRT visual encoder"]
    V --> P
    P --> E["Qwen2.5-VL-3B AWQ LLM engine"]
    E --> D["INT4 GEMV dispatch plugin"]
    D --> G["Jetson Orin NX · CUDA SM 87"]
```

The frontend runs on the Mac; model inference and the visual encoder run on Jetson. No external inference API is required.

## Results

### End-to-end INT4 A/B benchmark

![Decode A/B throughput and latency reduction](assets/e2e_decode.png)

| Decode workload (past KV length) | Baseline (tokens/s) | Optimized (tokens/s) | Latency reduction | Paired wins |
|---|---:|---:|---:|---:|
| 128 | 40.2479 | 40.5864 | 0.834% | 5/5 |
| 512 | 39.8423 | 40.1753 | 0.829% | 5/5 |
| 1024 | 39.3508 | 39.6554 | 0.768% | 5/5 |
| 512, no CUDA Graph | 37.3772 | 37.5932 | 0.575% | 5/5 |

The same-engine result is **a modest, consistent decode improvement**, not a multi-fold overall speedup. Prefill 512 was effectively unchanged (+0.010% throughput); prefill 1024 was slightly slower (-0.413%).

### CUDA microbenchmarks

![INT4 kernel latency by projection shape](assets/int4_kernels.png)

The final dispatch's shape-weighted latency estimate was 16.866 → 16.245 ms (**3.682% reduction**, a kernel-level estimate, not measured model E2E). The standalone V5 dispatch matched the selected V3 variant bit-for-bit for the tested seeds. Nsight Systems confirmed all four specialized dispatch paths executed.

### Numerical and answer consistency

| Evaluation (baseline vs optimized) | Result |
|---|---:|
| Objective answers, exact output agreement | 12/12 |
| Objective answers, exact accepted answer accuracy | 9/12 each |
| Open-ended text, exact output agreement | 5/8 |
| Open-ended text, aligned top-1 token agreement | 99.506% |
| Visual prompts, exact output agreement | 4/4 |

Small numerical differences can change generated text; this is not a claim of bit-identical end-to-end inference or broad model accuracy equivalence. See the raw results and [evaluation notes](docs/benchmark.md).

## Hardware and software

| Component | Tested configuration |
|---|---|
| Jetson | Orin NX 16 GB, MAXN_SUPER, SM 87 |
| OS | NVIDIA L4T R36.4.7, aarch64 |
| CUDA toolkit | 12.6.85 |
| TensorRT | 10.3.0.30 |
| TensorRT-Edge-LLM | Source snapshot reporting 0.10.0 |
| Model | Qwen2.5-VL-3B-Instruct-AWQ, group size 128 |
| Runtime limits | Batch 1, max input 1024, KV capacity 2048 |
| Visual engine | maxHW 2048 raw visual tokens |
| Frontend | Open WebUI 0.14.3 |

The exact upstream git commit was not available in the original source snapshot. Version alone is not sufficient for compatibility; use the source fingerprint in [environment/engine_and_plugin_hashes.txt](environment/engine_and_plugin_hashes.txt) and the patch checks before building.

## Quick start

This repository is a **patch-based extension**, not a standalone full TensorRT distribution. Provide a compatible NVIDIA TensorRT-Edge-LLM source tree with the required dependencies, and a separately built LLM/visual engine bundle.

```bash
# Jetson, in this repository
export EDGE_LLM_DIR=/path/to/compatible/TensorRT-Edge-LLM
export BUILD_DIR="$EDGE_LLM_DIR/build-orin"
export VENV_PATH="$HOME/edgellm-server"
export LLM_ENGINE_DIR=/path/to/awq/llm
export MULTIMODAL_ENGINE_DIR=/path/to/multimodal/engines
bash scripts/apply_patches.sh "$EDGE_LLM_DIR" all
bash scripts/setup_server_env.sh
bash scripts/build.sh
export PLUGIN_PATH="$BUILD_DIR/libNvInfer_edgellm_plugin.so"
bash scripts/start_server.sh
```

On the Mac, with the Jetson service running:

```bash
ssh -N -L 127.0.0.1:8000:127.0.0.1:8000 user@JETSON_IP
# In another terminal:
curl http://127.0.0.1:8000/v1/models
python3 scripts/test_api.py
bash scripts/start_webui.sh
```

Open `http://127.0.0.1:8081`, configure an OpenAI-compatible Chat Completions connection to `http://127.0.0.1:8000/v1`, choose no authentication for this loopback-only test, and select model ID `llm`. Disable built-in tools/terminal/memory and enable Vision. For the complete configuration and safety limits, see [deployment](docs/deployment.md).

## Repository layout

```text
kernels/              FP16 experiments, INT4 benchmark and final dispatch
experiments/          Archived V4b fusion ablation sources
patches/              Runtime CUDA and WebUI vision changes
scripts/              Build, serving, API test and A/B benchmark helpers
benchmarks/           Recorded measurements, sanitized raw results, summaries
environment/          Tested configuration, source/engine fingerprints
docs/                 Reproduction instructions, methods and caveats
assets/               Figures generated from measured results
demo/                 Instructions for adding actual browser demo media
```

## Scope and limitations

- Hardware was a single Orin NX; results are not generalizable across GPUs or models.
- New helper scripts were assembled from the recorded workflow; they have not been re-executed end-to-end on a Jetson in this packaging pass.
- The earlier FP16 LM-head plugin is an exploratory branch. A four-group control showed the normal builder alone removes the large earlier bottleneck; the final deployed engine uses the default builder and **INT4** dispatch plugin, not the custom FP16 LM-head plugin.
- Vision uploads support Base64 data URLs (not arbitrary image URLs), with conservative resizing. Long chats, extreme aspect ratios and multiple images can still exceed the engine profile; the demo is batch one. Video + Base64 images is unsupported.
- Actual browser screenshots or recordings are to be added by the project owner, not fabricated.

## Acknowledgements

Built on [NVIDIA TensorRT-Edge-LLM](https://github.com/NVIDIA/TensorRT-Edge-LLM), [Qwen2.5-VL-3B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct-AWQ), the [MIT HAN Lab AWQ](https://github.com/mit-han-lab/llm-awq) kernel lineage and [Open WebUI](https://github.com/open-webui/open-webui). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Source notices are preserved. Model weights, engines, upstream application source, private paths and compiled libraries are not packaged.
