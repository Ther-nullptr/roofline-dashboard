# 实例 1：3D VAE Encoder 7.39× 无损提速——因果前缀裁切、`NDHWC` 全链路与单遍 Norm+SiLU 融合

> **所属原则**：[无损优化原则 1（零冗余计算）、原则 2（布局一致与零拷贝）、原则 3（单遍融合）](./01-lossless-optimization-principles.md)  
> **核心源码**：`src/robotics_bench/optimizations/cosmos_vae_fast.py`、`src/robotics_kernels/common/vae.py`  
> **核心效果**：Jetson AGX Thor 上 Wan2.1 3D VAE Encoder 由 **`553.5 ms → 74.9 ms`（7.39×）**（LIBERO `452.3 → 62.2 ms`, **7.27×**）；RTX 6000 Ada 上由 `~204.5 ms → ~47 ms`（独立 `cudnn.benchmark=True` 达 `38.07 ms`）；且全部无损，**零精度损失**。

---

## 一、问题背景：为什么 3D VAE 是“伪饱和”的头号案例？

在 Cosmos-Policy 动作推理（RoboCasa 41 帧 / LIBERO 33 帧，224×224）中，原版模型先用 Wan2.1 3D VAE Encoder 将整段视频编码为 latent，再交由 28 层 2B DiT 做 5 步去噪。

如果你直接对原版 3D VAE 跑 GPU Profiler，会看到一个极具欺骗性的画面：**cuDNN 3D Conv 占了绝大部分耗时，GPU 利用率看起来很高**——很容易让人误以为“已经饱和，无损没空间了”。但拆开代码与计算图后，会发现 **3 个巨大的无损浪费**：

1. **大量数学上完全无用的帧在空跑 3D Conv**：RoboCasa 41 帧视频输入中，第 `0..4` 帧是恒定不变的占位黑帧，后 24 帧（`17..40`）在动作推理中根本不参与有效条件帧（`condition_frames = 5`），而 Wan2.1 3D VAE 是**严格时间因果**的（`CausalConv3d` + 因果 `downsample3d`）——后面的帧不可能反向影响前面 latent！
2. **默认 `NCDHW` 布局导致海量 `nhwc_to_nchw` / `nchw_to_nhwc` 隐式转置**：cuDNN 最快的 3D Conv Tensor Core 内核（`xmma_fprop` / `cutlass3x`）原生要求 `channels_last_3d`（`NDHWC`）；PyTorch 默认 `NCDHW` 让 cuDNN 在每一层卷积前后反复插入全局内存转置，且遇到 `Resample`（3D→2D 下采样再还原 3D）就会立刻退回 `NCDHW`。
3. **5D 张量上的多遍 `RMS_norm + Affine + SiLU`**：原版 PyTorch 写法 `x / norm * scale * gamma + bias` 再接 `F.silu`，在 5D 高分辨率特征图上触发 4–5 遍完整的 HBM 读写。

---

## 二、优化 1：精确因果前缀截断 + 常量帧缓存（原则 1）

### 优化前
每次推理都把完整 `T_raw = 41`（RoboCasa）或 `33`（LIBERO）帧送进 3D VAE Encoder，再从输出的 11/9 个 latent 帧中切出前 `5/4` 个作为 DiT 的条件帧，其余 60%+ 的卷积算力直接扔掉。

### 优化后核心代码（`src/robotics_bench/optimizations/cosmos_vae_fast.py`）

先用纯代数几何计算精确的因果有效区间：

```python
def exact_prefix_plan(input_frames: int, condition_frames: int, factor: int) -> dict:
    """Compute exact 4-frame causal prefix/active/suffix geometry."""
    latent_frames = 1 + (input_frames - 1) // factor
    prefix_frames = 1 + factor                      # 帧 0 (黑帧) + 帧 1..4 (本体占位黑帧)
    active_end = 1 + (condition_frames - 1) * factor
    return {
        "input_frames": input_frames,               # RoboCasa: 41 | LIBERO: 33
        "latent_frames": latent_frames,             # RoboCasa: 11 | LIBERO: 9
        "condition_frames": condition_frames,       # RoboCasa: 5  | LIBERO: 4
        "prefix_frames": prefix_frames,             # 5 帧常量黑帧（首次编码后缓存因果状态）
        "active_start": prefix_frames,              # 5
        "active_end": active_end,                   # RoboCasa: 17 | LIBERO: 13
        "active_frames": active_end - prefix_frames,# RoboCasa: 12 帧 | LIBERO: 8 帧！
        "skipped_suffix_frames": input_frames - active_end,
        "factor": factor,
    }
```

**优化前后的计算量变化**：
- **RoboCasa**：`41 帧 → 仅算 12 帧`（前 5 帧常量黑帧通过 `torch.equal` 校验后直接复用缓存的 `feat_cache` 与 latent；尾部 24 帧跳过），**直接砍掉 70.7% 的 3D 卷积计算量**；
- **LIBERO**：`33 帧 → 仅算 8 帧`（跳过 20 帧尾部 + 缓存 5 帧黑帧），**直接砍掉 75.8% 的 3D 卷积计算量**；
- **数学契约**：由于 Wan2.1 全部卷积严格因果且末层 `conv1` 为 `1×1×1` 不混叠时间维，在有效条件 latent 帧上与原版 **逐比特等价**！

---

## 三、优化 2：全链路 `NDHWC` + 零拷贝 `as_strided` `Resample`（原则 2）

### 优化前
即使你把 `nn.Conv3d` 权重转成了 `channels_last_3d`，一旦特征图流过 `Resample` 模块：
```python
# 原版 Resample：把 5D [B, C, T, H, W] 强行 reshape 成 4D [B*T, C, H, W] 做 2D 下采样
xt = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)  # 触发大拷贝并退回 NCHW！
y = mod.resample(xt)
y = y.view(b, t, c, oh, ow).permute(0, 2, 1, 3, 4)     # 再次退回 NCDHW！
```
每一次 `Resample` 都会把 `NDHWC` 打回 `NCDHW`，迫使后续所有 3D Conv 继续忍受布局转换惩罚。

### 优化后核心代码（`src/robotics_bench/optimizations/cosmos_vae_fast.py`）

将所有 `Conv3d` 权重转为 `channels_last_3d`（`NDHWC`）、所有 `Conv2d` 权重转为 `channels_last`（`NHWC`），并用**零拷贝 `as_strided` 视图**打通 5D `NDHWC` 与 4D `NHWC` 的边界：

```python
def _resample_forward(mod, x, feat_cache=None, feat_idx=None):
    b, c, t, h, w = x.size()
    xt = x.permute(0, 2, 1, 3, 4)
    # 若上游已是 NDHWC（逻辑 [B, T, C, H, W] 的物理排布为 [B, T, H, W, C]），
    # 合并 B*T 维度后天然就是 4D NHWC，直接 as_strided 零拷贝视图！
    if (
        xt.stride(1) == h * w * c
        and xt.stride(3) == w * c
        and xt.stride(4) == c
        and xt.stride(2) == 1
    ):
        y = xt.as_strided((b * t, c, h, w), (h * w * c, 1, w * c, c))
    else:
        y = xt.reshape(b * t, c, h, w).contiguous(memory_format=torch.channels_last)

    y = mod.resample(y)
    oh, ow = y.size(2), y.size(3)
    # 4D NHWC 输出同样零拷贝还原为 5D NDHWC！
    if y.is_contiguous(memory_format=torch.channels_last):
        y = y.as_strided(
            (b, c, t, oh, ow),
            (t * oh * ow * c, 1, oh * ow * c, ow * c, c),
        )
    else:
        y = (
            y.view(b, t, c, oh, ow)
            .permute(0, 2, 1, 3, 4)
            .contiguous(memory_format=torch.channels_last_3d)
        )
    ...
    return y
```

**优化前后变化**：
- 5D `NDHWC` ↔ 4D `NHWC` 切换成本从“两次整张量 HBM 重排拷贝”降为 **0 字节搬运、0 个拷贝 kernel**；
- 全部 4 个编码阶段的 3D/2D 卷积全程直达 cuDNN 最快 Tensor Core Implicit-GEMM 路径。

---

## 四、优化 3：2D 分块单遍 `NDHWC` `ChannelNorm + Affine + SiLU` 融合（原则 3）

### 优化前
```python
# 5D 张量上触发 4–5 遍完整 HBM 读写：
norm = x.norm(dim=1, keepdim=True).clamp(min=1e-12)
y = (x / norm) * scale * gamma + bias
out = F.silu(y)
```

### 优化后核心代码（`src/robotics_kernels/common/vae.py`）

因为特征图已经是 `NDHWC`（通道 `C` 在内存中**连续排布**！），每个空间像素 `(n, t, h, w)` 的全部 `C` 个通道是一段连续向量。我们编写 2D 分块 Triton kernel `_vae_norm_affine_cl_2d`，1 遍读入 `[BLOCK_N, BLOCK_C]`，在寄存器内完成 L2 归约、仿射与 16-bit 精确 LUT `SiLU`：

```python
@triton.jit
def _vae_norm_affine_cl_2d(
    X, GAMMA, BIAS, TABLE, OUT, N,
    C: tl.constexpr, SCALE: tl.constexpr,
    HAS_BIAS: tl.constexpr, SCALAR_BIAS: tl.constexpr,
    ACTIVATE: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    row_offs = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    col_offs = tl.arange(0, BLOCK_C)
    mask = (row_offs[:, None] < N) & (col_offs[None, :] < C)
    ptrs = row_offs[:, None] * C + col_offs[None, :]

    x = tl.load(X + ptrs, mask=mask, other=0.0).to(tl.float32)
    # 严格保留原生 BF16 舍入边界，保证 bit-exact 对齐
    norm = tl.maximum(tl.sqrt(tl.sum(x * x, axis=1, keep_dims=True)), 1e-12).to(tl.bfloat16).to(tl.float32)
    value = tl.div_rn(x, norm).to(tl.bfloat16).to(tl.float32)
    value = (value * SCALE).to(tl.bfloat16).to(tl.float32)
    gamma = tl.load(GAMMA + col_offs, mask=col_offs < C, other=1.0).to(tl.float32)
    value = (value * gamma[None, :]).to(tl.bfloat16).to(tl.float32)
    if HAS_BIAS:
        bias = tl.load(BIAS + col_offs, mask=col_offs < C, other=0.0).to(tl.float32)
        value = (value + bias[None, :]).to(tl.bfloat16)
    else:
        value = (value + SCALAR_BIAS).to(tl.bfloat16)
    if ACTIVATE:
        # 65536 项 16-bit 精确 SiLU LUT 查表，与 PyTorch 原生 F.silu 逐比特一致
        index = value.to(tl.uint16, bitcast=True).to(tl.int32)
        value = tl.load(TABLE + index)
    tl.store(OUT + ptrs, value, mask=mask)
```

最后将整个固定 12/8 帧活跃区间的 VAE Encoder 捕获进 **CUDA Graph**（`vae_cuda_graph`），彻底消除所有层间发射间隙。

---

## 五、优化前后实测效果

> **测量口径**：`weights: random_init_timing_only`，完整 Wan2.1 3D VAE Encoder（224×224，RoboCasa 41 帧 / LIBERO 33 帧），BF16 严格无损。

| 设备 | 任务场景 | 原版 `original` (ms) | 优化后 `lossless` (ms) | 3D VAE 无损加速比 | 备注 |
| --- | --- | ---: | ---: | ---: | --- |
| **Jetson AGX Thor** (`SM11.0`, 20 SMs) | RoboCasa (`T=41 → 12`) | 553.5 | **74.9** | **7.39×** | 带动整策略无损 `1720.3 → 696.2 ms (2.471×)` |
| **Jetson AGX Thor** (`SM11.0`, 20 SMs) | LIBERO (`T=33 → 8`) | 452.3 | **62.2** | **7.27×** | 带动整策略无损 `1376.9 → 582.0 ms (2.366×)` |
| **RTX 6000 Ada** (`SM8.9`, 142 SMs) | RoboCasa (`T=41 → 12`) | ~204.5 | **~47.0**（独立 `cudnn.benchmark`: **38.07**） | **4.35×–5.37×** | 剩余耗时 ~79% 为纯 cuDNN 3D Conv |
| **RTX 6000 Ada** (`SM8.9`, 142 SMs) | LIBERO (`T=33 → 8`) | ~161.0 | **~33.6**（独立 `cudnn.benchmark`: **26.27**） | **4.79×–6.13×** | 无损逼近物理上限 |

---

## 六、可迁移经验总结

1. **永远不要只看 GPU 利用率就宣布“无损饱和”**：原版 3D VAE 满屏都是 cuDNN 3D Conv，却藏着 70% 的因果冗余帧；
2. **`channels_last_3d` 必须端到端全链路打通**：哪怕漏掉一个 `Resample` 节点，整个管线就会在 `NDHWC ↔ NCDHW` 之间反复抽搐；
3. **布局选对后，融合算子事半功倍**：正是因为切换到了 `NDHWC`，通道 `C` 变得内存连续，2D 分块 `ChannelNorm + SiLU` 才能做到满带宽合并访存。
