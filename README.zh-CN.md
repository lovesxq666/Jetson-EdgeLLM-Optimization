# Jetson EdgeLLM 推理优化

[English](README.md)

这是一个面向 Jetson Orin NX 16GB 的多模态大模型端侧推理项目。使用 Qwen2.5-VL-3B-Instruct-AWQ 和 NVIDIA TensorRT-Edge-LLM，以 Nsight 性能分析为依据，进行 CUDA INT4 GEMV 专用算子优化、TensorRT 插件集成、端到端验证，并接入 Open WebUI。

## 主要贡献

1. 对 LM Head 的 FP16 GEMV 进行 Baseline、Warp、Half2 和插件实验；通过四组控制实验区分构建器和插件的影响。
2. 对 AWQ INT4 GEMV 进行同步、线程块大小、累加及调度实验，最终选择四类投影的统一 Shape Dispatch，并保留原版回退路径。
3. 对同一份 TensorRT Engine 仅替换插件，在 MAXN_SUPER 模式下实施五轮交替 A/B Decode 实验；同时检查实际加载插件和 Nsight 核函数轨迹。
4. 编译 C++ Python Binding，提供本地 OpenAI 兼容 HTTP API，修复 Base64 图片格式兼容及视觉 Engine 容量问题，完成网页交互。

## 性能结果

![实测端到端性能](assets/e2e_decode.png)

- 同 Engine 的 Decode 推理延时下降 0.768–0.834%；禁用 CUDA Graph 的 KV 512 下降 0.575%。
- KV 128 的吞吐率由 40.2479 提升至 40.5864 tokens/s。
- V5 微基准的投影加权延时估算下降 3.682%，并不是整个模型加速 3.682%。
- Prefill 512 基本不变，Prefill 1024 略有下降。
- 客观答案测试两组都是 9/12；12 个客观请求输出完全一致，开放文本 5/8 一致，视觉 4/4 一致。不能将小样本一致性描述为全面无精度损失。

详细数据见 [benchmark.md](docs/benchmark.md)、`benchmarks/summary/` 和 `benchmarks/raw/`。

## 部署

macOS 前端 → SSH 隧道 → Jetson Python API → TensorRT-Edge-LLM C++ Runtime → INT4 插件与视觉 Engine。

建议按照 [deployment.md](docs/deployment.md) 构建兼容框架、应用补丁以及启动服务；[cuda_optimization.md](docs/cuda_optimization.md) 记录算子技术路线。源代码快照版本为 0.10.0，具体 upstream Git commit 未保留；通过 SHA256 和补丁 dry-run 进行匹配检查，不应盲目替换新版源代码。

最终部署使用默认构建器的 AWQ Engine + INT4 dispatch，不将早期 Half2 插件的混杂指标当作最终加速。仓库中的实测结果来自开发板；新增运行脚本在当前整理环境中做过语法和数据检查，仍需在 Jetson 上复跑。

源模型和 TensorRT Engine 需自行获取、导出和构建，不随仓库发布。网页演示素材由项目作者根据实际运行情况补充，参见 [demo](demo/README.md)。
