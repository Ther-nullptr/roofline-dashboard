# 有损与低精度量化优化的系统原则：四规则融合、保精度阶梯与硬件 Roofline

> **摘要**：当模型通过 [无损饱和审计](./01-lossless-optimization-principles.md) 后，BF16/FP16 的 2-byte 权重与激活带宽墙已无法靠软件技巧打破，必须进入有损优化。本文系统阐述跨架构（Ampere/Ada `INT8`/`INT4` 与 Blackwell/Thor `FP8`/`MXFP8`/`NVFP4 W4A4`）的 **有损四规则融合框架**、**4 步保精度阶梯**、**正交非线性杠杆**、**传统编译器与云端 Megakernel 的适用边界**，以及 **四维 Pareto 验收纪律**。

---

## 一、前提纪律：为什么必须以 `lossless` 为直接锚点？

在评估任何有损优化方案时，必须同时跑通三协议并列报告两个加速比：
1. **`original`**：未优化原版 BF16；
2. **`lossless`**：饱和无损 BF16（共享全部融合、缓存、布局与 CUDA Graph）；
3. **`lossy`**：在 `lossless` 基础上叠加低精度量化或其他有损杠杆。

- `vsOrig = original_gpu_ms / candidate_gpu_ms`（端到端总收益）；
- **`vsLossless = lossless_gpu_ms / candidate_gpu_ms`（唯一诚实的量化增量收益）**。

此外必须遵守**格式与后端诚实性**：明确区分 `INT4`（有符号 4-bit 整数 + per-row/per-channel FP32 scale + INT32 累加）与 `NVFP4`（block-16 E2M1 + UE4M3 TMA swizzled scale + FP32 累加），绝不混称，也不把 fake quant 或仅入队（enqueue-only）计时当作真实端到端加速。

---

## 二、量化算子融合的四条通用原则（4 Universal Quantized Fusion Rules）

为什么很多团队直接替换 `nn.Linear` 为量化层后，单算子 GEMM 快了 2×，端到端反而变慢或几乎没提速？答案几乎总是：**省下来的 GEMM 时间全被激活量化、打包、转置、零拷贝破坏和重复启动吃光了。**

所有 Transformer / DiT / VLM / VLA 的线性层量化，都可以统一拆解为 **4 条跨架构通用融合规则**（在 Ampere/Ada INT 与 Blackwell/Thor FP 上保持 1:1 统一 Python 契约）：

```text
[Rule 1: GEMM-In 生产端融合]       [Rule 2: Fan-Out 共享与拼接]       [Rule 3: GEMM-Out Epilogue]
[Residual] → [Norm] → [Mod/Act] ──► 单遍共享 Quant/Pack 或拼接权重 ──► 低精度 Tensor Core GEMM +
(1遍读BF16直接出打包低精度,         (多兄弟仅打包1次; 零拷贝Strided)    EVT反量化/Bias/零拷贝对齐切片
 严禁写回BF16中间张量)                              │
                                   [Rule 4: 跨步复用与 CUDA Graph]
                        外提不变量/打包缓冲复用 + 全量化链路 100% Graph-Capture-Safe
```

### Rule 1：GEMM-In / Producer Fusion（生产端融合）
紧接在量化 Linear 之前的任何 memory-bound 行级操作，**必须**融进激活量化打包 kernel，保证 BF16 输入只读一次、绝不落盘中间激活：
- **Norm/Modulation 边界**：`[Residual] → LayerNorm / RMSNorm → [AdaLN / AdaRMS] → Quant/Pack`。例如 DiT 最热的四合一 `Residual + LayerNorm + AdaLN + Quant`（4 遍 HBM 压成 1 遍），以及混合位宽场景下单遍同时吐出 `INT4 + INT8` 两套打包缓冲（详见 [实例 4](./06-case-dit-four-in-one-prequant-and-strided-views.md)）。
- **Attention 输出边界**：`SDPA [B, H, S, D]` 直接按行转置切片并量化打包（`prepare_bhsd_quant`），彻底省去 `o_proj`/`to_out` 前的 `.transpose().reshape().contiguous()` 整张量拷贝。
- **Activation 边界**：`GELU` / `Gated-GELU` / `SwiGLU` 直接消费上游输出（包括非连续 strided 视图）完成激活并量化打包，避免在宽 MLP（`K=4096–16384`）上物化 BF16 中间张量。

### Rule 2：Fan-Out / Sibling Fusion（同源扇出共享与拼接）
同一份激活喂给多个兄弟 Linear（如 `q/k/v_proj`、`gate/up_proj`）时：
1. **共享激活打包**（`PackedActivations` / `PackedFpActivations`）：同一边界只量化打包 1 次，载体对象实现 `.shape` / `.dtype` / `.device` 等透明契约以无缝透传给上层模型；
2. **加载期同精度权重拼接**（`IntegerProjectionGroup` / `merged_qkv` / `merged_gate_up`）：拼成单次更宽 GEMM 提升高 SM 卡占有率，并通过零拷贝 strided 视图切分给下游融合消费者（**严禁**对切片调用 `.contiguous()` 或 `.reshape()`）。

### Rule 3：GEMM-Out / Epilogue Fusion & 零拷贝对齐填充
- **寄存器内 Epilogue 融合**：利用 CUTLASS EVT 在 Tensor Core 累加后直接完成 `acc * row_scale * col_scale + bias → BF16`（并提供 `biasless` 编译期特化省去无偏置读）。
- **零拷贝非对齐 Padding**：大量视觉/多模态 MLP 维度并非 32 整倍数（如 Qwen3-VL / SigLIP 的 `4304`，`4304 % 32 == 16`），在 `from_linear` 离线填充权重、在 Triton PreQuant 掩码车道 `valid = idx < K` 自动补 `0.0`、在 GEMM 输出按需切回 `out_features`，实现 **0 额外 padding kernel**（详见 [实例 5](./07-case-blackwell-thor-nvfp4-mxfp8-engineering.md)）。

### Rule 4：Cross-Step Reuse & CUDA-Graph Safety（跨步复用与图安全）
- 确保全部 PreQuant 缓冲分配、scale 计算（尽量选单遍块缩放 `MXFP8` / `NVFP4` / per-row `INT`，消除每层 `torch.zeros((1,))` `FillFunctor` 风暴与全局 `atomic_max`）和 GEMM 调用 100% 兼容 CUDA Graph 捕获。

---

## 三、速度之外的另一半：4 步保精度阶梯（拒绝 Naive 4-Bit 崩盘）

直接把所有层一刀切压到 W4A4，在真实权重上经常出现精度断崖。系统化的有损工程必须沿以下 4 步逐级推进：

1. **Step 1 — 离群值与动态范围画像（Outlier Profiling）**：在 `32–128` 条真实校准样本上统计各层激活/权重的通道峰值、99.9% 分位与峰度，优先标出经典高风险层（LLM `down_proj`、DiT 首尾块与 time/patch embedding、VLA action readout head）。
2. **Step 2 — 零/极低开销等效变换**：
   - **SmoothQuant / AWQ**：离线将激活离群通道的缩放因子迁入权重并折叠进上游 Norm（**0 额外运行时 kernel**），显著压平 `W8A8` 动态范围；
   - **Hadamard / QuaRot 正交旋转**：针对 `W4A4`（INT4 / NVFP4），将少数尖刺通道的能量均匀打散到全通道，防止 block-16/per-row 截断崩盘。
3. **Step 3 — 敏感度驱动混合精度（90/10 Pareto 甜点）**：按层计算校准 SQNR / 输出 L2 敏感度，把最敏感的 **5%–10% 层**（首尾层、极端离群层、动作头）留在 `BF16` 或 `FP8`，其余 **90%–95%** 全部压至 4-bit——典型收益是以 `< 5%` 延迟代价挽回 `> 95%` 任务精度（例如 Cosmos 渐进 `W4-T3 / T6 / T8` 混合挡位）。
4. **Step 4 — PTQ → QAT / LoRA 恢复红线**：预先约定质量红线（PPL / FID / 机器人任务成功率 SR）；若 PTQ + 平滑旋转 + 混合精度仍越线，明确升级到轻量 LoRA/QAT 恢复，绝不带病上线。

---

## 四、硬件 Roofline 与正交非线性有损杠杆

同样一套量化，在不同硬件和不同模型上表现截然不同（详见 [实例 6](./08-case-cross-device-roofline-ada-vs-thor.md)）：
- **高 SM 数据中心卡（142-SM Ada, 960 GB/s）**：小 `M`（如 `M=50` Action Expert 或 `M=1` LLM Decode）下非 Split-K 量化 GEMM 极易 SM 饥饿（反而不如 cuBLASLt Split-K BF16），需分层选范围或评估 Weight-Only `W4A16`；
- **低 SM 边缘 Blackwell（20-SM Thor, ~273 GB/s）**：20 SM 极易打满且深度带宽受限，权重 4× 压缩（单遍 `NVFP4 W4A4`）直接兑现 **2.3×+ `vsLossless`**；
- **大序列高 `M`（如 Cosmos DiT `M=1764–2156`）**：Per-Tensor FP8 的两遍全局 `amax` 读写会吃掉大量带宽，切单遍 **MXFP8 (block-32 UE8M0)** 立省近百毫秒；
- **当 `GEMM_share <= 40%` 撞上 Amdahl 墙时**，必须叠加**正交非线性有损杠杆**：
  - **Diffusion / DiT**：步数蒸馏（Consistency / Rectified Flow）→ CFG 裁剪 → 跨步特征缓存（TeaCache / TaylorSeer）→ FP8/SageAttention；
  - **LLM 长上下文**：KV-Cache 量化（FP8/INT4 KV）+ 稀疏/驱逐注意力；
  - **VLM / 视觉重负载**：视觉 Token Pruning / Merging 与视觉主干量化。

---

## 五、关于传统编译器、云端 Megakernel 与四维 Pareto 验收

1. **传统编译器（`torch.compile` / TensorRT）的边界**：在成熟架构上，传统编译器很擅长 Rule 3 标准 8-bit Epilogue 与简单逐点融合，但对非标多模态（四合一 DiT PreQuant、单遍双位宽打包、4-bit 非对齐填充、跨步复用）及保精度闭环仍力不从心，最佳模式是用其作底座，再用定制融合补齐边界。
2. **云端 LLM Megakernel 的取舍**：DeepEP 面向跨卡 MoE 通信，DeepGEMM 强绑定 Hopper `SM90a`；全模型 Megakernel 在异构 VLA/大激活 Video DiT 和 20-SM 边缘卡上极易因寄存器溢出适得其反。更优路径是**局部微 Megakernel**（如 CuTe 持久 `GEMM + SwiGLU + FP4-Output`，或仅对 `M=30–50` 超瘦 Action Head 10 步去噪做局部持久核）。
3. **四维 Pareto 账本**：最终决策绝不只看单个 `median ms`，而是在 **（Latency Median & P99、Trained Quality/SR、Peak Memory、边缘 3–5 分钟热稳态功耗/延迟）** 四维约束下选择前沿方案；若激进 4-bit 导致任务零成功，如实记录偏差与失败，绝不计算成功条件加速比。

---

## 下一步阅读

- 理论上篇：[无损推理优化的四条核心原则](./01-lossless-optimization-principles.md)
- 有损与 Roofline 代码实例拆解：
  - [实例 4：四合一 `Residual+LayerNorm+AdaLN+Quant`、单遍双位宽与零拷贝 Strided 视图](./06-case-dit-four-in-one-prequant-and-strided-views.md)
  - [实例 5：Jetson AGX Thor (`SM11.0`) 内核实战：硬件 PTX `NVFP4`、单遍 `MXFP8` 与 `4304→4320` 零拷贝对齐](./07-case-blackwell-thor-nvfp4-mxfp8-engineering.md)
  - [实例 6：跨设备 Roofline 与 Amdahl 复盘：142-SM Ada vs 20-SM Thor](./08-case-cross-device-roofline-ada-vs-thor.md)
