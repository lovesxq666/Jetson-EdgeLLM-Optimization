# Upstream sources and modifications

This repository packages experiments and modifications built on NVIDIA TensorRT-Edge-LLM (source snapshot reporting 0.10.0). The final dispatch and its variants derive from upstream CUDA files bearing NVIDIA Apache-2.0 notices and MIT HAN Lab permissive-license notices. Those notices are retained verbatim in the source files. The upstream Apache-2.0 text is included as LICENSE.

- NVIDIA: https://github.com/NVIDIA/TensorRT-Edge-LLM — CUDA code lineage, C++ runtime, Python server.
- MIT HAN Lab: https://github.com/mit-han-lab/llm-awq — original AWQ kernel lineage; MIT notice retained in derived code.
- Qwen: https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct-AWQ — separately acquired model/weights.
- Open WebUI: https://github.com/open-webui/open-webui — separately installed unmodified UI, not redistributed here.
- Pillow: used by image resizing, not vendored.

Modifications: the project adds shape-specialized INT4 kernels and dispatch, exploratory FP16 GEMV kernels/plugin, a Base64 image/resize server patch, engineering documentation and benchmark helpers. The final CUDA source and actual dispatched variant hashes are retained for reproducibility; patches document exact changes relative to upstream.

The project owner should review the proposed Apache-2.0 license for new project contributions before public release, and confirm their rights to publish all experimental code and media. This notice does not change third-party license terms. No upstream model weights, binary engines, compiled libraries or Open WebUI source are included.
