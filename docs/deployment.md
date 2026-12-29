# Jetson deployment guide

## 1. Prerequisites and upstream source

Tested on a Jetson Orin NX 16 GB, NVIDIA L4T 36.4.7, CUDA toolkit 12.6.85, TensorRT 10.3.0.30, Python 3.10.12. The installed TensorRT-Edge-LLM snapshot reports 0.10.0 but the source directory was originally extracted rather than a git checkout; the exact git revision is unknown.

Obtain [NVIDIA TensorRT-Edge-LLM](https://github.com/NVIDIA/TensorRT-Edge-LLM) and the matching source/third-party dependencies following its installation docs. Check the baseline kernel SHA256 against `environment/engine_and_plugin_hashes.txt` before patching. A later release may require adapting the patch and retesting; do not assume a version tag alone matches.

Keep the official source tree unmodified for baseline and make a separate clean working copy for optimization. Do not patch inside a live build used by another project. The wrapper scripts assume paths to your source and engine artifacts are supplied as environment variables.

## 2. Model export and engine build

The actual run used Qwen2.5-VL-3B-Instruct-AWQ exported to ONNX and built with TensorRT-Edge-LLM. Weight export and quantization were a separate earlier phase; its complete original scripts and model files are not present in this source export. Reproduce that stage using NVIDIA's version-compatible export instructions rather than using an arbitrary new exporter. The following build commands are templates based on the original bundle config; first check `--help` in the compatible upstream tools.

```bash
# With compatible ONNX export and upstream tools already built:
"$BUILD_DIR/examples/llm/llm_build" \
  --onnxDir "$LLM_ONNX_DIR" \
  --engineDir "$LLM_ENGINE_DIR" \
  --maxBatchSize 1 --maxInputLen 1024 --maxKVCacheCapacity 2048

# See visual_build --help: the tested visual bundle had maxHW=2048.
"$BUILD_DIR/examples/multimodal/visual_build" \
  --onnxDir "$VISUAL_ONNX_DIR" \
  --engineDir "$MULTIMODAL_ENGINE_DIR" \
  --maxImageTokens 2048
```

The LLM bundle used the default builder, includes `llm.engine`, `config.json`, tokenizer/chat-template metadata, `embedding.safetensors` and `external_int4_ffn_weights.safetensors`. The multimodal bundle contains `visual/visual.engine` plus configuration. Preserve the engine profile and use the same engine bundles for baseline/optimized comparison. The exact prior build flags for the whole visual exporter are not available, so visual engine reconstruction is a template, not an exact replay.

Do not rebuild existing verified engines just to apply the Python vision patch.

## 3. Apply patches, install Python dependencies, build

```bash
export EDGE_LLM_DIR=/path/to/optimized/TensorRT-Edge-LLM
export BUILD_DIR="$EDGE_LLM_DIR/build-orin"
export VENV_PATH="$HOME/edgellm-server"
bash scripts/apply_patches.sh "$EDGE_LLM_DIR" all
bash scripts/setup_server_env.sh
bash scripts/build.sh
```

The exact baseline and optimized CUDA source fingerprints are checked. If the patch cannot apply, stop and obtain the compatible upstream source. The server patch adds `image_url` message conversion, strict Base64 decoding via existing media helpers, Pillow resizing, and passes image bytes to the existing C++ binding. No model weights or kernel binaries are modified by it.

The test used direct installation of the local Server extra's listed dependencies rather than editable installation; the original build backend failed editable packaging. The extension was compiled with pybind11 3.1.0, and package 3.0.4 was installed later per the source metadata. The helper uses 3.1.0 for build headers and leaves it installed; this is a documented difference from the original runtime dependency state. No PyTorch export stack is required for basic serving of prebuilt engines.

For baseline build, use a clean unpatched tree with its own `BUILD_DIR`; the same build script builds the baseline plugin. Keep the generated `.so` and its versioned SONAME symlinks together.

## 4. Start server

```bash
export LLM_ENGINE_DIR=/path/to/Qwen-AWQ/llm
export MULTIMODAL_ENGINE_DIR=/path/to/Qwen-VL-Engine
export PLUGIN_PATH="$BUILD_DIR/libNvInfer_edgellm_plugin.so"
bash scripts/start_server.sh
```

The script sets `EDGELLM_PYBIND_DIR`, `PYTHONPATH`, `LD_LIBRARY_PATH`, and `EDGELLM_PLUGIN_PATH`. The tested board used an archived optimized library (SHA256 c457…1221). New builds may have different binary hashes; confirm the loaded file in `/proc/<PID>/maps` and validate the actual dispatch using profiling.

Server listens on 127.0.0.1:8000 only. Stop previous server if the port is occupied. For the Mac, forward the port via SSH; use a separate terminal:

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8000:127.0.0.1:8000 user@JETSON_IP
curl http://127.0.0.1:8000/v1/models
python3 scripts/test_api.py
```

Model ID is normally `llm` for an engine directory named llm; override `MODEL_ID` for the test if needed. The test sends text plus synthetic red/blue and large image requests sequentially. Check model responses and Jetson logs; no external package is needed for the test.

## 5. Frontend

Install uv on the Mac using [its official instructions](https://docs.astral.sh/uv/getting-started/installation/). Start `bash scripts/start_webui.sh`. The default port is 8081 (8000 is used by the model service). First startup downloads frontend software packages; offline mode deliberately avoids downloading its optional Hugging Face embedding model. RAG/document embedding is not configured.

In Open WebUI v0.14.3:

1. Create a local admin account.
2. Settings → Connections → Add OpenAI-compatible (Chat Completions).
3. API URL: `http://127.0.0.1:8000/v1`; Auth: None; default provider.
4. Select model `llm`. Under model capabilities, disable Builtin Tools, terminal, memory, code interpreter; enable Vision and File Upload.
5. Start a fresh conversation and test a short text query, then upload a small image.
6. Test one larger image and look for `[Image Resize]` in server logs.

The browser must use the server's local address through the SSH tunnel. Do not expose an unauthenticated server publicly. Model requests are local; do not add unrelated cloud API connections if you want a fully local setup.

## 6. Operational limitations

The current engine has max input 1024, KV capacity 2048 and visual maxHW=2048. The WebUI patch reduces the longest image side to at most 560 for a single Base64 image and divides the budget conservatively across multiple images. It accepts up to 8 Base64 images, 10 MiB decoded bytes per image and 25 million input pixels; any large history, unusual aspect ratio, or additional media can still exceed model capacity. It does not support mixed video/Base64 image requests, external image URLs, or tool-aware templates requiring extra Transformers dependencies. Keep prompts and chats short and use fresh chats for new images. Downscaling may remove fine detail.

See [troubleshooting](troubleshooting.md) for observed issues.
