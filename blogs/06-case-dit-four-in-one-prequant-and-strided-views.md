# 实例 4：四合一 `Residual + LayerNorm + AdaLN + Quant/Pack` 与 Strided 零拷贝视图——打通有损融合的“最后一公里”

> **所属原则**：[有损优化 Rule 1（生产端融合）与 Rule 2（同源共享与零拷贝视图）](./02-lossy-quantization-principles.md)  
> **核心源码**：`src/robotics_kernels/ampere_ada/modulation.py`、`src/robotics_kernels/ampere_ada/prequant.py`、`src/robotics_kernels/blackwell/prequant.py`、`src/robotics_bench/optimizations/fusion_template.py`  
> **核心效果**：消除 DiT 块间 4 遍 HBM 往返、在渐进混合精度（Cosmos `W4-T3/T6/T8`）下实现**单遍同时产出 INT4 + INT8 双缓冲**，并在 π0.5 上揪出并修复 `ProjectionSlice` 的 `.contiguous()` / `.reshape()` 隐藏拷贝陷阱，单靠去拷贝在 Thor 上立省 **`-17.5 ms`**。

---

## 一、问题背景：为什么“低精度 GEMM 快了 2×，整模型却只快 1.1×”？

在把 DiT、VLM 或 Action Expert 的 `nn.Linear` 替换为真实低精度 GEMM（CUTLASS INT8/INT4 或 FP8/NVFP4）后，首次跑 `--profile` 往往会看到两个让人意外的大头桶：
1. **`quant_pack` + `norm_rope` + `elementwise` 吃掉了 GEMM 省下的一半时间**：在 DiT 的每个子块边界，原版需要依次执行 `x = x + gate * y`（写回 HBM）→ `LayerNorm(x)`（读+写 HBM）→ `y * (1 + scale) + shift`（读+写 HBM）→ `quantize_pack(y)`（读+写 HBM），整整 **4 遍全局显存读写**；
2. **`copy_mem` 突然暴涨**：一旦在合并的 `ProjectionGroup`（`gate_proj + up_proj`）切片上调用 `.contiguous()` 或 `x.reshape(rows, k)`，PyTorch 就会悄悄触发整张量 `direct_copy_kernel`，在 Thor 的 LPDDR5X 上能凭空烧掉 **17.5 ms**！

---

## 二、优化 1：四合一 `Residual + LayerNorm + AdaLN + Quant/Pack`（4 op → 1 kernel）

### 优化前
```python
# 4 次独立 kernel 发射 + 4 遍完整 BF16 激活 HBM 读写：
res = x + gate * y                      # HBM write #1 (BF16)
normed = F.layer_norm(res, (K,), eps=e) # HBM read #1 + write #2 (BF16)
mod = normed * (1.0 + scale) + shift    # HBM read #2 + write #3 (BF16)
packed = quantize_and_pack(mod, bits)   # HBM read #3 + write #4 (INT/FP + scales)
```

### 优化后核心代码（`src/robotics_kernels/ampere_ada/modulation.py`）

只启动 **1 个 Triton kernel**（`_prepare_residual_norm_modulation`），在寄存器里一气呵成，**同时写出精确的 BF16 残差**（供后续 skip connection 使用）以及**直接可送入 CUTLASS Tensor Core 的低精度打包激活**：

```python
@triton.jit
def _prepare_residual_norm_modulation(
    X, SCALE, SHIFT, Q, S,
    K: tl.constexpr, PAD: tl.constexpr, TOKENS: tl.constexpr,
    SS: tl.constexpr, HS: tl.constexpr, BITS: tl.constexpr,
    BLOCK: tl.constexpr, EPS: tl.constexpr,
    Y, GATE, GS: tl.constexpr, RESIDUAL,
):
    row = tl.program_id(0)
    index = tl.arange(0, BLOCK)
    valid = index < K
    # 1. 门控残差（严格保留原生 BF16 舍入边界）并写出精确 BF16 residual
    x = tl.load(X + row * K + index, valid, 0)
    y = tl.load(Y + row * K + index, valid, 0).to(tl.float32)
    gate = tl.load(GATE + (row // TOKENS) * GS + index, valid, 0).to(tl.float32)
    residual = (x.to(tl.float32) + (y * gate).to(x.dtype).to(tl.float32)).to(x.dtype)
    tl.store(RESIDUAL + row * K + index, residual, valid)

    # 2. 寄存器内直接做无仿射 LayerNorm（不落盘！）
    val = residual.to(tl.float32)
    mean = tl.sum(val, 0) / K
    centered = tl.where(valid, val - mean, 0.0)
    variance = tl.sum(centered * centered, 0) / K
    normalized = (centered * tl.rsqrt(variance + EPS)).to(x.dtype)

    # 3. 寄存器内做 AdaLN 调制 -> 立即动态量化并打包为 INT8 或 INT4（低 nibble 放偶数列）
    _pack_modulated_row(
        normalized, row, SCALE, SHIFT, Q, S, K, PAD, TOKENS, SS, HS, BITS, BLOCK
    )
```

Blackwell/Thor 端（`src/robotics_kernels/blackwell/prequant.py::prepare_residual_norm_modulation`）实现了完全 1:1 对称的四合一融合，直接吐出 `FP8` / `MXFP8` / `NVFP4` 打包激活，**上层模型代码无需区分硬件架构**。

---

## 三、优化 2：渐进混合精度下的“单遍双位宽打包”（Rule 2）

在 Cosmos 渐进混合精度（`W4-T3 / T6 / T8`）中，同一个归一化+调制边界下游可能同时挂着 **INT8 投影（如敏感的 Q/K）** 和 **INT4 投影（如 V / MLP）**。如果各自量化一遍，就会多读一遍 HBM 并多做一次 `LayerNorm + AdaLN + max(|x|)` 归约。

在 `src/robotics_kernels/ampere_ada/prequant.py` 中，`prepare_dual_modulation_quant` 在**同一遍 kernel** 内算出调制值 `value` 和行最大值 `maximum`，顺手同时写出 `q8, s8` 与 `q4, s4` 两套缓冲，包装进统一的 `PackedActivations({8: ..., 4: ...})` 容器：
- 下游每个量化 Linear 只需调用 `packed.for_bits(linear.bits)` 即可零拷贝取走对应位宽的打包缓冲；
- `PackedActivations` 同步实现了 `@property def shape`（返回 `(*leading, logical_k)`）、`.dtype`、`.device`，确保上游 HuggingFace/Qwen/Gemma 注意力层读取 `hidden_states.shape[:-1]` 时完全透明无感知。

---

## 四、优化 3：揪出并消灭 Strided `ProjectionSlice` 隐藏拷贝陷阱（立省 `-17.5 ms`）

### 问题现场
当 `ProjectionGroup` 把 `gate_proj` 与 `up_proj` 合并成单个宽矩阵并输出 `(B, S, 2*I)` 后，通过 `.narrow(-1, ...)` 切出的 `gate` 和 `up` 是**行间非连续、但最后一维连续（`stride(-1) == 1, stride(-2) == 2*I`）**的视图。

踩坑代码长这样：
```python
# 错误写法 #1：显式 .contiguous() 直接触发整张量 direct_copy_kernel！
out = down.forward_gelu(gate.contiguous(), up.contiguous())

# 错误写法 #2：Triton wrapper 里看似无害的 .reshape(rows, k)！
# 当 tensor 非连续时，PyTorch .reshape() 会悄悄分配内存并做全张量拷贝！
matrix = x.reshape(rows, k)
```
在 Jetson AGX Thor 上跑 π0.5（10 步 Action Expert + 18 层 PaliGemma）时，这两行隐藏拷贝在 `--profile` 的 `copy_mem` 桶里直接烧掉了 **`+17.5 ms`**！

### 正确修复（`src/robotics_kernels/ampere_ada/prequant.py` & `blackwell/prequant.py`）
1. 只检查最内维连续 `g_c = gate if gate.stride(-1) == 1 else gate.contiguous()`（保留 `stride(-2) == 2*I` 不做拷贝！）；
2. 展平前导维度时用 `x.view(rows, k)`（或显式传入 `SX = g_c.stride(-2)` 行步长），绝不用会静默拷贝的 `.reshape()`；
3. 在 Triton kernel 内按 `row * SG + offs` 与 `row * SU + offs` 直接跨步加载 `(gate, up)`，一次完成 `SiLU(gate) * up` / `GELU(gate) * up` + 量化打包！

---

## 五、优化 4：声明式 `ModelFusionSpec`——让新模型 40 行代码白嫖全部 4 规则

为了避免每来一个新模型都复制粘贴 500 行补丁，我们在 `src/robotics_bench/optimizations/fusion_template.py` 抽出了声明式引擎 `ModelFusionSpec` + `apply_fusion_spec()`：

```python
# 以 DynamicVLA 为例（src/robotics_bench/optimizations/dynamicvla.py）：
# 只需声明 NormQuantBoundary / ActQuantBoundary / SiblingLinearGroup，不写一行 kernel 胶水代码！
spec = ModelFusionSpec(
    model_name="dynamicvla",
    norm_boundaries=tuple(norm_boundaries),
    act_boundaries=tuple(act_boundaries),
    sibling_groups=tuple(sibling_groups),
    candidate_selector=selector,
)
with apply_fusion_spec(model, spec, precision="fp4", scopes=("text", "expert")) as report:
    ...
```

---

## 六、优化前后效果总结

| 优化点 | 优化前瓶颈 | 优化后效果（实测验证） |
| --- | --- | --- |
| **四合一 `Residual+LN+AdaLN+Quant`** | DiT 每子块 4 遍 HBM 往返 | 1 遍读入输出精确 BF16 残差 + 打包量化激活；Ψ₀ Thor `NVFP4-all` 的 `Elem` 压至仅 **`0.38 ms`**、`Copy` 仅 **`0.15 ms`** |
| **单遍双位宽打包**（`prepare_dual_modulation_quant`） | 混合位宽边界重复量化 2 遍 | 支撑 Cosmos Ada 渐进混合档平稳过渡：`INT8 331.9 → T3 321.7 → T6 308.2 → T8 275.2 → INT4 260.2 ms` |
| **Strided 零拷贝 PreQuant**（消除 `.contiguous()` / `.reshape()`） | π0.5 Thor 隐藏拷贝 `+17.5 ms` | `copy_mem` 归零，π0.5 Thor `NVFP4 text+expert` 压至 **`113.80 ms`**（`2.040× vsOrig` / `1.402× vsLossless`） |
| **SDPA `prepare_bhsd_quant`** | Attention 后 `transpose.reshape.contiguous` 全张量拷贝 | 直接读取 `[B, H, S, D]`（含双流切片）进量化打包，彻底消灭 Attention 输出拷贝 |

---

## 七、可迁移经验总结

1. **量化后一定要盯住 `copy_mem` 和 `quant_pack` 两个桶**：只要量化后 `copy_mem` 比 `lossless` 反而变大了，99% 是 `.contiguous()` 或 `.reshape()` 在非连续视图上漏了拷贝；
2. **所有融合必须保持“可逆上下文 + 统一打包契约”**：让 `PackedActivations` 模拟张量的 `.shape/.dtype/.device`，能让上层模型代码几乎零侵入地吃满 4 规则融合。
