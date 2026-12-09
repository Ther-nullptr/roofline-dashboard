# 实例 5：Jetson AGX Thor (`SM11.0`) 低精度内核实战——硬件 PTX `NVFP4`、单遍 `MXFP8`、2D 分块防溢出与 `4304→4320` 零拷贝对齐

> **所属原则**：[有损优化 Rule 1 / Rule 3 与 Blackwell/Thor 跨架构内核工程](./02-lossy-quantization-principles.md)  
> **核心源码**：`src/robotics_kernels/blackwell/prequant.py`、`src/robotics_kernels/blackwell/fp8_linear.py`、`src/robotics_kernels/blackwell/fp4_linear.py`、`src/robotics_kernels/blackwell/cute_fp4_swiglu.py`  
> **核心效果**：在 Jetson AGX Thor（`SM11.0`, 20 SMs, ~273 GB/s LPDDR5X）上，将 Cosmos Per-Tensor FP8 的 `156.1 ms` 量化开销通过单遍 **MXFP8** 一举砍掉 **`-93.3 ms`**；将 Ψ₀ 全模型 **NVFP4 (`W4A4`)** 的 GEMM 从 `47.71 ms` 压至 **`16.02 ms`（2.98×）**，端到端跑到 **`24.51 ms`（40.8 Hz，`2.337× vsLossless` / `3.490× vsOrig`）**，逼近 142-SM 桌面卡 RTX 6000 Ada（`21.02 ms`）！

---

## 一、问题背景：把量化算子搬上 Blackwell / Thor 踩到的 5 个硬核大坑

在将 Ampere/Ada 成熟的 INT8/INT4 四规则框架移植到 Blackwell 架构的边缘旗舰 **Jetson AGX Thor (`SM11.0`)** 上时，我们遇到了 5 个教科书级的真实工程瓶颈：

1. **工具链坑**：Triton 3.6.0 自带的 `ptxas-blackwell` 尚不认识 `sm_110a`（报错 `Value 'sm_110a' is not defined for option 'gpu-name'`）；
2. **非 32 对齐维度崩盘**：Qwen3-VL / SigLIP 等视觉 MLP 中间维为 **`4304`**（`4304 % 16 == 0`，但 **`4304 % 32 == 16`**！），直接送进要求 32 对齐的 CUTLASS NVFP4 / MXFP8 GEMM 会当场 `TORCH_CHECK` 崩溃；
3. **Per-Tensor FP8 两遍量化带宽爆炸**：在 Cosmos DiT（`M = 1764–2156`）上，Per-Tensor `cutlass_e4m3` 需要 Stage-1 写回 BF16 中间张量 + 全局 `atomic_max` 求 `amax`，Stage-2 再读回整张量转 FP8——在 273 GB/s LPDDR5X 上光 `Quant/Pack` 就吃掉了 **`156.1 ms`**，几乎把 FP8 GEMM 收益全吃光！
4. **软件 E2M1 量化指令过多 + 宽 MLP 寄存器溢出**：早期用 18+ 条向量比较/掩码指令做软件 E2M1 截断，且单 CTA 按整行 `BLOCK=8192` 加载宽 MLP，直接触发 **32 KB Local Memory 寄存器溢出**，速度暴跌；
5. **TMA 128×4 Swizzled Scale 布局复杂**：CUTLASS SM100/110 的 `NVFP4`（block-16 `UE4M3`）和 `MXFP8`（block-32 `UE8M0`）都要求 scale factor 按硬件 TMA `128×4` 交错排布，不能线性存储。

---

## 二、逐个击破：5 项 Blackwell / Thor 核心内核工程

### 1. 硬件单周期 PTX 指令替代 18+ 条软件比较（Bit-Exact 对齐 CUTLASS）
在 `src/robotics_kernels/blackwell/prequant.py` 中，通过 `tl.inline_asm_elementwise` 直接调用 Blackwell 原生 1-cycle 转换指令 `cvt.rn.satfinite.e2m1x2.f32`（经 GPU 单测与 CUTLASS CUDA `__nv_cvt_float2_to_fp4x2(..., __NV_E2M1, cudaRoundNearest)` 验证 **100% 逐比特 `torch.equal`**）：

```python
@triton.jit
def _cvt_f32x2_to_e2m1x2(lo, hi):
    """Blackwell hardware 1-cycle FP32x2 -> packed E2M1x2 (low nibble=lo, high=hi)."""
    return tl.inline_asm_elementwise(
        asm="{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; cvt.u32.u8 $0, tmp; }",
        constraints="=r,f,f",
        args=[lo, hi],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)
```

### 2. TMA 128×4 Swizzled Scale Factor 与单遍 NVFP4 / MXFP8 打包
在同一个 tile 写出逻辑里，直接算好硬件 TMA `128×4` 交错偏移并一次性写入（零独立 swizzle kernel！）：

```python
@triton.jit
def _store_nvfp4_tile(value, row, col_start, Q, S, PAD: tl.constexpr, TILE: tl.constexpr, BLOCKS_K: tl.constexpr):
    groups = tl.reshape(value, (TILE // 16, 16))
    max_abs = tl.max(tl.abs(groups), axis=1)
    scale_fp8 = tl.where(max_abs > 0.0, max_abs * (1.0 / 6.0), 1.0).to(tl.float8e4nv)
    scale_deq = scale_fp8.to(tl.float32)
    inv_scale = 1.0 / tl.where(scale_deq > 0.0, scale_deq, 1.0)

    # TMA 128x4 swizzled scale offset（零额外重排 kernel）
    sf_idx = (col_start // 16) + tl.arange(0, TILE // 16)
    row_i64, sf_i64 = row.to(tl.int64), sf_idx.to(tl.int64)
    sf_off = (
        ((row_i64 >> 7) * BLOCKS_K << 9)
        + ((row_i64 & 0x1F) << 4)
        + (((row_i64 & 0x7F) >> 5) << 2)
        + ((sf_i64 >> 2) << 9)
        + (sf_i64 & 0x3)
    )
    tl.store(S + sf_off, scale_fp8.to(tl.uint8, bitcast=True), sf_idx < (PAD // 16))

    # 硬件 PTX 1-cycle 打包为 E2M1x2（低 nibble=偶数列，高 nibble=奇数列）
    scaled = tl.reshape(groups * inv_scale[:, None], (TILE // 2, 2))
    lo, hi = tl.split(scaled)
    packed = _cvt_f32x2_to_e2m1x2(lo, hi)
    pair_idx = (col_start // 2) + tl.arange(0, TILE // 2)
    tl.store(Q + row * (PAD // 2) + pair_idx, packed, pair_idx < (PAD // 2))
```

对于大 `M`（`M >= 128`）的 FP8 层，通过 `_store_mxfp8_tile` 自动切换为 **单遍 block-32 `MXFP8`（E4M3 + UE8M0 2 的幂次 scale）**：彻底干掉 Per-Tensor FP8 的 Stage-2 整张量 HBM 重读与全局 `atomic_max` 争用，同时把 scale 粒度从整张量细化到每 32 元素一组！

### 3. 2D 分块 `TILE_K = 256/512` + 内联 ALU 激活（彻底消除寄存器溢出）
- 对所有 $K$ 维独立的生产者（raw pack、GELU、Gated-GELU、SwiGLU、BHSD 转置），不再把整行 `K=8192/16384` 塞进单个 CTA，而是启动 **2D 网格 `(rows, cdiv(pad_k, TILE_K))`**（`TILE_K = 256` 或 `512`），**寄存器溢出直接归零**；
- 激活函数在宽 $K$ 场景改用内联 ALU（`0.5 * x * (1 + tl.math.erf(x * 0.70710678...))`、`x * tl.sigmoid(x)`），消除 128 KB LUT 随机访存带来的 L1 Cache 抖动。

### 4. 非对齐维度（`4304 → 4320`）零拷贝透明 Padding
- **`from_linear` 离线阶段**：`padded_in = ceil_align(K, 32)`、`padded_out = ceil_align(N, 32)`，将权重与 bias 零填充后离线打包；
- **Triton PreQuant 阶段**：加载时用 `valid = idx < K` 掩码，越界车道自动填 `0.0` 并打包到 `PAD = 4320`（**0 额外 padding kernel**）；
- **GEMM 输出阶段**：仅当 `padded_out != out_features` 时切回 `[..., :out_features]`。

### 5. CuTe 持久 `GEMM + SwiGLU + FP4-Output` 进阶融合 + `sm_110a` 工具链修复
- 在 `src/robotics_kernels/blackwell/cute_fp4_swiglu.py` 中，用 CUTLASS CuTe DSL 将 `Gate+Up` NVFP4 GEMM、SwiGLU 与下游 `down_proj` 的 FP4 重打包融进单持久核，连宽 MLP 中间激活都不落盘；
- 工具链修复只需两行环境变量将 Triton 指向本机 CUDA 13.x 的 `ptxas`：
  ```bash
  export TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas
  export TRITON_PTXAS_BLACKWELL_PATH=/usr/local/cuda/bin/ptxas
  ```

---

## 三、优化前后实测效果（Jetson AGX Thor, `SM11.0`, 20 SMs, MAXN）

> **测量口径**：`weights: random_init_timing_only`，`torch 2.10.0+cu130`，`warmup=3, repeats=10` 纯 GPU 中位数。

### 1. Cosmos 完整动作策略：Per-Tensor FP8 → 单遍 MXFP8 → NVFP4

| 任务 | `lossless` (ms) | Per-Tensor `FP8 (e4m3)` | **单遍 `+MXFP8`**（净省） | **单遍 `NVFP4 (W4A4)`**（vsOrig / vsLL） |
| --- | ---: | ---: | ---: | ---: |
| **Cosmos-RoboCasa** (`T=41`, `M=2156`) | 696.22 | 671.22 (`1.037×`) | **577.89 (`-93.3 ms`!, `1.205×`)** | **524.51 (`3.280× / 1.327×`)** |
| **Cosmos-LIBERO** (`T=33`, `M=1764`) | 581.95 | 530.19 (`1.098×`) | **459.37 (`-70.8 ms`!, `1.267×`)** | **410.24 (`3.356× / 1.419×`)** |

*(Cosmos DiT 纯 GEMM 耗时从 BF16 `279.3 ms` 压降至 NVFP4 `96.5 ms`，单 GEMM 加速 **2.89×**！)*

### 2. Ψ₀ (36-D)：从无损 `57.27 ms` 到 `NVFP4` **`24.51 ms`（40.8 Hz）**

| 挡位 | 总 GPU (ms) | `vsOrig` | `vsLossless` | BF16 GEMM | 低精度 GEMM | Quant/Pack | Norm/RoPE | Elem | Copy | Other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lossless-bf16` | 57.27 | 1.494× | 1.000× | 47.71 | 0.00 | 0.00 | 3.57 | 3.09 | 0.98 | 0.04 |
| `lossy-fp8-all (+mxfp8)` | 36.81 | 2.324× | **1.556×** | 0.23 | 26.53 | 4.78 | 1.83 | 1.01 | 0.16 | 0.04 |
| **`lossy-fp4-all (NVFP4)`** | **24.51** | **3.490×** | **2.337×** | **0.23** | **16.02** | **3.39** | **1.82** | **0.38** | **0.15** | **0.04** |

- 全模型 369 个线性层实现几乎 100% 覆盖（残余 `BF16 GEMM` 仅 `0.23 ms`），**低精度 GEMM 相对 BF16 加速 2.98×**（`47.71 → 16.02 ms`），`Quant/Pack` 被压在仅 `3.39 ms`，`Copy` 仅 `0.15 ms`、`Other` 仅 `0.04 ms`！

---

## 四、可迁移经验总结

1. **大 `M` 下坚决远离 2-pass Per-Tensor FP8**：单遍 block-32 `MXFP8` 或 block-16 `NVFP4` 不仅砍掉一半 HBM 流量，量化粒度还更细；
2. **宽 MLP 打包必用 2D 分块 + 硬件 PTX**：`BLOCK=8192` 的隐式寄存器溢出足以把 4-bit 收益吃光；
3. **把非对齐 Padding 藏进 Triton 掩码车道**：遇到 `4304` 这类非 32 对齐维度，绝不要单独起一个 `F.pad` 拷贝 kernel。
