# 实例 6：为什么同一套量化在 Ada 和 Thor 上效果截然不同？四大 VLA/世界模型跨设备 Roofline 深度复盘

> **所属原则**：[有损优化硬件 Roofline 诊断与 Amdahl 边界](./02-lossy-quantization-principles.md)  
> **核心源码**：`benchmarks/inference/bench_synthetic.py`、`docs/cross-device-inference-benchmarks.md`  
> **核心结论**：同一套模型与同一套四规则融合框架，在 **RTX 6000 Ada（142 SMs, ~960 GB/s）** 与 **Jetson AGX Thor（20 SMs, ~273 GB/s）** 上呈现出 3 种截然不同的 Roofline 行为——不看 SM 数、内存带宽、活跃 `M` 和非 GEMM 占比就盲目量化，必然踩坑。

---

## 一、评测框架设计：为什么必须同时抓 `Other < 1%` 与三协议？

在 `benchmarks/inference/bench_synthetic.py` 中，我们为所有模型建立了统一零权重合成评测与算子分类框架：
1. **三协议同进程直出**：`original` → `lossless` → `lossy`，同时计算 `vsOrig` 与 **`vsLossless`**；
2. **严格算子分类优先级**：`quant_pack → attention → conv → gemm_fp4 → gemm_fp8 → gemm_int → gemm_bf16 → norm_rope → copy_mem → elementwise → other`，并强约束 **`Other < 1%`**。
   - **真实排雷案例**：首次在 Blackwell/Thor 上跑 Profiler 时，`Other` 桶突然高达 70%+！排查 `top_kernels` 发现 Blackwell 上 cuBLASLt BF16 GEMM 换了全新符号前缀 **`nvjet_*`**；补上 `nvjet` 正则后 `Other` 立刻降到 **`0.07%`**，整个 Roofline 瞬间透明。

```python
# benchmarks/inference/bench_synthetic.py — 严格优先级算子分类器（节选）
def classify_cuda_kernel(name: str) -> str:
    low = name.lower()
    # 1. PreQuant 融合核必须排在 norm / elementwise 之前，避免误归类
    if any(tok in low for tok in ("_prepare", "_rmsnorm_quant", "_norm_modulation_fp_kernel",
                                  "_bhsd_fp_", "_silu_mul_fp_", "pack_matrix_fp4", "pack_bf16_mxfp8")):
        return "quant_pack"
    if any(tok in low for tok in ("fmha", "flash_attn", "flash_fwd", "efficient_attention", "cudnn_sdpa")):
        return "attention"
    if any(tok in low for tok in ("xmma_fprop", "implicit_convolve", "cudnn", "conv3d", "conv2d")):
        return "conv"
    # 2. 低精度 GEMM 必须排在通用 gemm_bf16 之前
    if any(tok in low for tok in ("e2m1", "nvf4", "nvfp4", "fp4")):
        return "gemm_fp4"
    if any(tok in low for tok in ("e4m3", "mx_float8", "mxfp8", "mxf8f6f4", "fp8")):
        return "gemm_fp8"
    if any(tok in low for tok in ("integer_subbyte", "defaultgemmwithvisitor", "i16832", "i16864", "int4", "int8")):
        return "gemm_int"
    # 3. 必须显式包含 Blackwell cuBLASLt 前缀 "nvjet"，否则 SM100/110 上 BF16 GEMM 会全落入 other！
    if any(tok in low for tok in ("nvjet", "gemm", "gemv", "cutlass", "cublas", "splitk", "s16816", "hmma")):
        return "gemm_bf16"
    ...
```

---

## 二、四大模型跨设备实测全景总表（Ada vs Thor）

> **测量口径**：`weights: random_init_timing_only`，RTX 6000 Ada 使用仓内 `ampere_ada` CUTLASS `INT8/INT4`，Jetson AGX Thor（MAXN 1575 MHz）使用仓内 `blackwell` CUTLASS `FP8/MXFP8/NVFP4`，均为纯 GPU 中位数（ms）。

| 模型（架构特征 & 活跃 `M`） | 设备 (SMs / 带宽) | `original` | `lossless` (`vsOrig`) | 8-bit 最优 (`vsLL`) | 4-bit 最优 (`vsOrig` / **`vsLL`**) |
| --- | --- | ---: | ---: | ---: | ---: |
| **Ψ₀ (36-D)**<br>Qwen3-VL-2B + 6L DiT (`M=30–308`) | **Ada** (142 SM, 960 GB/s)<br>**Thor** (20 SM, 273 GB/s) | 104.65<br>85.54 | 34.82 (`3.005×`)<br>57.27 (`1.494×`) | INT8-all: 28.39 (`1.227×`)<br>MXFP8-all: 36.81 (**`1.556×`**) | INT4-all: 21.02 (`4.978×` / `1.656×`)<br>**NVFP4-all: 24.51 (`3.490×` / `2.337×`!)** |
| **π0.5**<br>PaliGemma-2B + 300M Expert (`M=50/200`) | **Ada** (142 SM)<br>**Thor** (20 SM) | 356.35<br>232.15 | 115.90 (`3.075×`)<br>159.56 (`1.455×`) | INT8-text: 95.34 (`1.216×`) *(+expert反慢到98.87!)*<br>MXFP8 text+exp: 127.79 (`1.249×`) | INT4-text: 86.57 (`4.116×` / `1.339×`)<br>**NVFP4 text+exp: 113.80 (`2.040×` / `1.402×`)** |
| **Cosmos-RoboCasa**<br>3D VAE `T=41` + 28L DiT (`M=2156`) | **Ada** (142 SM)<br>**Thor** (20 SM) | 689.71<br>1720.31 | 493.60 (`1.397×`)<br>696.22 (`2.471×`) | INT8: 331.92 (`1.487×`)<br>MXFP8: 577.89 (`1.205×`) | INT4: 260.20 (`2.651×` / **`1.897×`**)<br>NVFP4: 524.51 (`3.280×` / `1.327×`) |
| **DynamicVLA**<br>FastViT 512×512 + Qwen2-0.5B (`M=50`) | **Ada** (142 SM)<br>**Thor** (20 SM) | 353.86<br>171.36 | 161.19 (`2.195×`)<br>72.72 (`2.356×`) | INT8: 159.80 (`1.009×`)<br>MXFP8: 70.10 (`1.037×`) | INT4: 150.21 (`2.356×` / **`1.073×`**)<br>NVFP4: 70.56 (`2.429×` / **`1.031×`**) |

---

## 三、三大物理规律深度拆解（为什么表现大相径庭？）

### 规律 1：小/中 `M` 访存密集模型（Ψ₀、π0.5 Expert）——Thor 的量化增量大幅反超 Ada！
1. **Wave Occupancy 反转（为什么 π0.5 Action Expert 在 Ada 反慢、在 Thor 暴赚 23 ms？）**
   - π0.5 Action Expert 的 `M = 50`，在 **142-SM RTX 6000 Ada** 上，一个常规非 Split-K 低精度瓦片（`64×64` 或 `128×128`）只发射 `16–48` 个 CTA，**让 65%–88% 的 SM 干瞪眼**；而 cuBLASLt BF16 自动开启 Split-K 填满了全部 142 个 SM！因此量化 Expert 反而从 `95.34 ms` 变慢到 `98.87 ms`。
   - 而在 **20-SM Jetson AGX Thor** 上，哪怕 `M = 30–50, N = 2048` 也能瞬间打满全部 20 个 SM，零空闲波次——因此量化 Expert 直接净省 **`-23 ms`**（NVFP4 `136.76 → 113.80 ms`）！
2. **内存带宽放大效应（为什么 Ψ₀ 在 Thor 上 `NVFP4 vsLossless` 高达 `2.337×`，而 Ada 仅 `1.656×`？）**
   - Thor 的统一内存 LPDDR5X 带宽（~273 GB/s）只有 Ada GDDR6（~960 GB/s）的约 **1/3.5**，因此小/中 `M` 线性层深度处于**纯访存受限区**；
   - 把权重字节砍 4×（BF16 → NVFP4），在带宽受限区几乎 1:1 转化为 GEMM 提速（`47.71 → 16.02 ms`, **2.98×**），让 20-SM 边缘 SoC 的端到端延迟（**`24.51 ms`**）几乎追平了 142-SM 桌面旗舰卡（**`21.02 ms`**）！

### 规律 2：大序列高算力 + 重 Attention 模型（Cosmos）——Amdahl 天花板决定了谁是主角
- 在 **Thor** 上，Cosmos-RoboCasa 无损阶段已经把 3D VAE 从 `553.5 → 74.9 ms`（7.39×），但进入有损量化后：
  - `NVFP4` 把 DiT 线性层从 `279.3 ms` 压到了 `96.5 ms`（**GEMM 单项提速 2.89×**）；
  - 可与此同时，不可线性质化的 **FlashAttention 稳稳占着 `146.9 ms`**，**3D VAE 占着 `74.9 ms`**（两项合计 `221.8 ms`，接近总耗时的一半！）；
  - 按 Amdahl 定律，整策略的 `vsLossless` 被物理锁死在 `1.327×`——**报告时必须同时列出 GEMM 加速（2.89×）和端到端上限（1.33×）**，并明确下一步应转向 **FP8/SageAttention 与步数蒸馏**。

### 规律 3：视觉主干主导的轻量模型（DynamicVLA）——线性量化彻底撞上 Amdahl 墙
- DynamicVLA 的 512×512 `FastViT` 视觉主干占了 `lossless` 后总耗时的 **~78%**，而 Qwen2-0.5B + Action Expert 线性层合计只占 **~22%**；
- 因此无论在 Ada 还是 Thor、无论 8-bit 还是 4-bit，线性量化的 `vsLossless` 全部卡死在 **`1.03×–1.07×`**——这正是为什么在动量化前必须先算 `GEMM_share`：遇到 `FastViT` 占 78% 的模型，第一时间该用 TensorRT/`torch.compile` 折叠并量化视觉 Conv 主干或裁剪视觉 Token，而不是死磕 22% 的后端线性层！

---

## 四、一张决策表带走：如何用 Roofline 选对优化方案

| 你在 `lossless` Profile 上看到的现象 | 真正瓶颈 | 最优下一步动作 |
| --- | --- | --- |
| `GEMM >= 75%` + 边缘低 SM 卡（Thor/Orin） | 内存带宽受限 | **全范围单遍 4-bit（NVFP4 / INT4）+ 4 规则融合**（常获 `2×+ vsLossless`） |
| `GEMM >= 70%` + 高 SM 卡（Ada/H100）+ 小 `M` (`<= 64`) | CTA Wave Occupancy 受限 | **分层消融 scope**，小 `M` 模块留 BF16 或换 **W4A16 Weight-Only（Marlin）** |
| `GEMM >= 50%` + 大 `M` (`>= 128`) + Blackwell | Per-Tensor 2-pass `amax` 带宽浪费 | **切单遍 `MXFP8` 或 `NVFP4` + 2D 分块** |
| `Attention >= 40%` 或 `Conv/Vision >= 60%` | Amdahl 非 GEMM 天花板 | **先攻 FP8/SageAttention、KV 量化、视觉主干编译量化、Token 裁剪或步数蒸馏** |
