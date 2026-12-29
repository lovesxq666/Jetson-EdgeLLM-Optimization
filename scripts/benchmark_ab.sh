#!/usr/bin/env bash
set -euo pipefail
: "${BENCH_BIN:?Set BENCH_BIN}"
: "${LLM_ENGINE_DIR:?Set LLM_ENGINE_DIR}"
: "${BASELINE_PLUGIN:?Set BASELINE_PLUGIN}"
: "${OPTIMIZED_PLUGIN:?Set OPTIMIZED_PLUGIN}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out="${OUT_DIR:-$root/out/ab_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$out"
[[ "$(sha256sum "$BASELINE_PLUGIN"|awk '{print $1}')" != "$(sha256sum "$OPTIMIZED_PLUGIN"|awk '{print $1}')" ]] || { echo "Plugins are identical"; exit 1; }
sha256sum "$BASELINE_PLUGIN" "$OPTIMIZED_PLUGIN" > "$out/plugin_hashes.txt"
files=()
for name in llm.engine config.json embedding.safetensors external_int4_ffn_weights.safetensors; do files+=("$LLM_ENGINE_DIR/$name"); done
sha256sum "${files[@]}" > "$out/engine_hashes.txt"
run_one() {
  local task="$1" mode="$2" length="$3" graph="$4" rep="$5" group="$6" plugin dst pid seen=0
  local -a args
  if [[ "$group" == baseline ]]; then plugin="$BASELINE_PLUGIN"; else plugin="$OPTIMIZED_PLUGIN"; fi
  plugin="$(realpath "$plugin")"
  dst="$out/${task}_${group}_r${rep}"; mkdir -p "$dst"
  args=(--engineDir "$LLM_ENGINE_DIR" --mode "$mode" --batchSize 1 --iterations "${ITERATIONS:-30}" --warmup "${WARMUP:-5}" --outputDir "$dst")
  if [[ "$mode" == decode ]]; then args+=(--pastKVLen "$length" --osl 1); else args+=(--inputLen "$length"); fi
  if [[ "$graph" == no_graph ]]; then args+=(--noCudaGraph); fi
  EDGELLM_PLUGIN_PATH="$plugin" LD_LIBRARY_PATH="$(dirname "$plugin"):${LD_LIBRARY_PATH:-}" \
    "$BENCH_BIN" "${args[@]}" > "$dst/run.log" 2>&1 &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    if [[ -r "/proc/$pid/maps" ]] && grep -Fq -- "$plugin" "/proc/$pid/maps"; then seen=1; fi
    [[ "$seen" == 1 ]] && break
    sleep 0.05
  done
  wait "$pid" || { echo "FAILED: $dst"; exit 1; }
  [[ "$seen" == 1 ]] || { echo "Plugin mapping unverified: $dst"; exit 1; }
  echo "$task $group r$rep: PASS (plugin verified)"
}
for spec in 'decode_128 decode 128 graph 5' 'decode_512 decode 512 graph 5' 'decode_1024 decode 1024 graph 5' 'decode_512_no_graph decode 512 no_graph 5' 'prefill_512 prefill 512 graph 3' 'prefill_1024 prefill 1024 graph 3'; do
  read -r task mode length graph repeats <<< "$spec"
  for ((r=1; r<=repeats; r++)); do
    if (( r % 2 )); then order=(baseline optimized); else order=(optimized baseline); fi
    for group in "${order[@]}"; do run_one "$task" "$mode" "$length" "$graph" "$r" "$group"; done
  done
done
sha256sum -c "$out/engine_hashes.txt"
echo "A/B results: $out"
