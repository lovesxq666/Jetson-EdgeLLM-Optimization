# Benchmark methodology and evidence

## Controlled INT4 comparison (V7)

- Single Jetson Orin NX 16 GB, MAXN_SUPER; recorded GPU 1173 MHz and EMC 3199 MHz.
- One fixed default-builder Qwen2.5-VL-3B AWQ engine, embedding weights, external INT4 FFN weights and config; all hashes verified unchanged before/after.
- Baseline and optimized plugin both built from the same source environment, differing in the INT4 GEMV specialization. Loaded library verified for each measured run.
- Alternating A/B order, five repeats per decode configuration, three repeats per prefill configuration; batch size 1, decoding one output token; separate no-graph test.
- Decode labels are past KV lengths, not generation lengths. Throughput is derived from measured latency in the recorded comparison log.
- `benchmarks/raw/e2e/` contains the original per-run CSVs (minor rounded throughput differences relative to derived log values are expected). `summary/e2e_runs.csv` reproduces the unrounded logged A/B observations; `summary/e2e_summary.csv` contains calculated aggregates. The model outputs in dataset files are not used to estimate tokens/s.

| Workload | Baseline ms | Optimized ms | Latency reduction |
|---|---:|---:|---:|
| Decode, KV 128 | 24.8460 | 24.6388 | 0.834% |
| Decode, KV 512 | 25.0990 | 24.8909 | 0.829% |
| Decode, KV 1024 | 25.4124 | 25.2172 | 0.768% |
| Decode, KV 512, no graph | 26.7543 | 26.6005 | 0.575% |
| Prefill, 512 | 277.8339 | 277.8071 | 0.010% |
| Prefill, 1024 | 569.7124 | 571.8468 | -0.375% |

Prefill throughput gains were +0.010% and -0.413%, respectively. Five out of five pairwise decode runs favor the optimized kernel in each decode workload. This is a small sample on one hardware device, not a statistical significance claim.

Nsight Systems recorded calls to all four optimized namespaces `opt_gate_up`, `opt_down`, `opt_q_o`, `opt_k_v`. Raw aggregate kernel timings are saved in `summary/nsys_gemv_kernels.csv`; profiling times and their GPU-time percentages must not be treated as end-to-end latency.

The V5 standalone shape-weighted estimated latency was 16.866230 → 16.245226 ms (3.681942% reduction); it is an estimate under the workload's projection counts. The measured E2E gain is reported separately.

### Repeat

Stop any live inference server before benchmarking. Build baseline and optimized plugins in **separate compatible source trees/build directories** (the original source snapshot should be backed up). Use the same bench executable and engine for both, and preserve the shared-library SONAME links. Inspect thermal and power settings, then run:

```bash
export BENCH_BIN=/path/to/build-orin/examples/llm/llm_bench
export LLM_ENGINE_DIR=/path/to/awq/llm
export BASELINE_PLUGIN=/path/to/baseline/libNvInfer_edgellm_plugin.so
export OPTIMIZED_PLUGIN=/path/to/optimized/libNvInfer_edgellm_plugin.so
bash scripts/benchmark_ab.sh
## For new results, supply the actual output directory printed by the script:
# python3 scripts/summarize_e2e.py out/ab_TIMESTAMP
# For archived results:
python3 scripts/summarize_e2e.py
```

The newly written A/B helper defaults to 30 timing iterations and 5 warmups per run; these defaults are provided for a reproducible rerun and are not claimed to be the exact lost original harness settings. It verifies process mapping and writes separate output folders, without overwriting the archived results. Inspect logs and results after running.

## FP16 LM-head control (earlier study)

The four groups distinguish A=low-memory builder original, B=low-memory builder + Half2 plugin, C=default builder original, D=default builder + Half2 plugin. At KV 512 with graph, the three-run means were A 66.7096 ms, B 25.1124 ms, C 25.0989 ms, D 25.1114 ms. A vs B alone would look like a large improvement, but C vs D is essentially unchanged. Thus the large A→B gain must not be attributed to an independent universal kernel speedup; the default builder resolves the bottleneck in this configuration. The final deployed path uses C-style default builder plus separate INT4 dispatch.

All extracted four-group measurements are in `summary/fp16_four_group_runs.csv` (108 recorded runs) and its summary table.

## Accuracy and numerical validation (V8)

The original test used temperature 0, batch 1; objective max generation 32, open-ended text and visual max generation 128. Included are 12 simple objective prompts, 8 open-ended prompts, and 4 visual examples. Visual input paths are portable placeholders `@UPSTREAM@`; upstream sample images are not included. They should be obtained with the compatible NVIDIA source tree.

- Objective exact-answer scores: baseline 9/12, optimized 9/12; all 12 output strings match.
- Open-ended output strings: 5/8 match; aligned token top-1 match 99.5058%, top-10 overlap 99.8188%, common-token logprob MAE 0.01061.
- Visual output strings: 4/4 match; aligned top-1 100%, top-10 overlap 99.6667%, common-token logprob MAE 0.00883.
- No failed runs in the recorded suite.

Output agreement is not ground-truth accuracy; only the objective suite has reference answers. The token-aligned metrics are the archived comparison results, not a broad/perplexity evaluation. The raw sanitized output JSON and prompt inputs are supplied for independent review. Some text outputs differ, so avoid claims of lossless full-model inference. For a quick check use `python3 scripts/check_accuracy.py` to recompute exact output/answer agreement from the archived JSON files.

## Provenance

Evidence excerpts contain lines from actual recorded E2E, dispatch and accuracy logs. They intentionally omit device-specific filesystem paths and unrelated logs. Original artifacts are outside this repository; the exact source/engine/plugin hashes are listed in `environment/engine_and_plugin_hashes.txt`.
