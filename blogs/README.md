# 推理系统优化实战专栏：从无损压榨到跨架构低精度量化

本系列文章系统总结了面向 **LLM、Diffusion/Flow DiT、VLM、VLA 与 3D VAE** 推理流水线的端到端系统优化方法论，并结合 **RTX 6000 Ada (`SM8.9`, 142 SMs)** 与 **Jetson AGX Thor (`SM11.0`, 20 SMs)** 上的真实代码与实测数据，逐一拆解优化前后的代码变化、底层硬件机理与实测加速效果。

> **测量口径说明**：文中所有端到端延迟数字均来自同架构随机初始化 BF16 权重 + 生产形状合成输入（`weights: random_init_timing_only`），严格区分 `original`（原版 BF16）、`lossless`（无损 BF16 锚点）与 `lossy`（低精度量化，报告 `vsOrig` 与 `vsLossless`），只代表真实计算与访存时延，不代表已训练权重的闭环任务成功率。

---

## 一、方法论总论（原则篇）

| # | 文章 | 核心内容 |
| --- | --- | --- |
| 01 | [无损推理优化的四条核心原则](./01-lossless-optimization-principles.md) | 无损优化 4 原则、Bit 级一致 vs 1–2 ULP 数值等价边界、**5 门限无损饱和审计**（如何确认无损已到顶）与分级阶梯效应 |
| 02 | [有损与低精度量化优化的系统原则](./02-lossy-quantization-principles.md) | 量化融合 4 原则（GEMM-In / Fan-Out / Epilogue / CUDA Graph）、**4 步保精度阶梯**、正交非线性杠杆、传统编译器与云端 Megakernel 边界及四维 Pareto 验收 |

---

## 二、代码实例精讲（实战篇）

### 无损优化实例
| # | 文章 | 聚焦技术 | 关键实测变化 |
| --- | --- | --- | --- |
| 03 | [3D VAE Encoder 7.39× 无损提速](./03-case-3d-vae-causal-prefix-and-ndhwc.md) | 因果精确前缀截断（41→12 帧）、全链路 `NDHWC` + 零拷贝 `as_strided` `Resample`、2D 分块单遍 `ChannelNorm+SiLU` | Thor 3D VAE **`553.5 → 74.9 ms`（7.39×）**；LIBERO **`452.3 → 62.2 ms`（7.27×）** |
| 04 | [消除 236 次隐式拷贝：Attention 前处理与双流 Joint QKV 融合](./04-case-attention-prep-and-joint-qkv-fusion.md) | 权重合并 + 原生 `enable_gqa=True` 消 56 次 `repeat_interleave`、单遍 `QKV+QKNorm+RoPE+BHSD`、`fused_joint_qkv_bhsd` 消 180 次 `torch.cat` + 裁末层死分支 | Ψ₀ Ada（`graph-first`）净省 **`-18.45 ms`**；Thor 净省 **`-7.28 ms`**，`Copy/Mem` 压至 `< 2%` |
| 05 | [从 Eager 反慢到 5 级单调阶梯：`condition_cache` 与分阶段 CUDA Graph](./05-case-condition-cache-and-staged-cuda-graph.md) | 去噪循环不变量外提、Bit-Exact `modulate`/`gated_residual`、三阶段独立 CUDA Graph 与 `--lossless-ladder` | 揭示 Ada Eager 反慢 `+5.40 ms` → `graph-first` 净赚 **`-11.05 ms`**；Thor `condition_cache` 单项 **`-16.60 ms`**，两序均严格单调 |

### 有损量化与 Roofline 实例
| # | 文章 | 聚焦技术 | 关键实测变化 |
| --- | --- | --- | --- |
| 06 | [四合一 `Residual+LN+AdaLN+Quant` 与 Strided 零拷贝视图](./06-case-dit-four-in-one-prequant-and-strided-views.md) | DiT 4 op→1 kernel、单遍同时产出 INT4+INT8 双缓冲、修复 `ProjectionSlice` `.contiguous()`/`.reshape()` 隐藏拷贝、声明式 `ModelFusionSpec` | π0.5 Thor 消拷贝立省 **`-17.5 ms`**；Ψ₀ Thor `Elem` 压至 `0.38 ms`、`Copy` 仅 `0.15 ms` |
| 07 | [Jetson AGX Thor (`SM11.0`) 低精度内核实战](./07-case-blackwell-thor-nvfp4-mxfp8-engineering.md) | 硬件 1-cycle PTX `cvt.rn.satfinite.e2m1x2.f32`、TMA 128×4 Swizzle、2D 分块防 32 KB 溢出、单遍 `MXFP8`、`4304→4320` 零拷贝对齐、CuTe 持久 SwiGLU | Cosmos 切单遍 MXFP8 立省 **`-93.3 ms`**；Ψ₀ NVFP4 GEMM 提速 **2.98×**，端到端 **`24.51 ms`（40.8 Hz, 2.337× vsLossless）** |
| 08 | [为什么同一套量化在 Ada 和 Thor 上效果截然不同？](./08-case-cross-device-roofline-ada-vs-thor.md) | 142-SM Ada vs 20-SM Thor 跨设备 Roofline 复盘：Wave Occupancy 反转、LPDDR5X 带宽放大、FlashAttention/FastViT Amdahl 墙 | 解释 π0.5 Expert 在 Ada 反慢 vs Thor 省 23 ms、Cosmos 2.89× GEMM 受限于 Attention、DynamicVLA 卡死 1.03–1.07× 的物理根因 |
