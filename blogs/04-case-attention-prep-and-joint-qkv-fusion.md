# 实例 2：消除 236 次隐式拷贝——Attention 前处理与双流 Joint QKV 单遍融合

> **所属原则**：[无损优化原则 2（零拷贝）与原则 3（单遍访存融合与原生后端）](./01-lossless-optimization-principles.md)  
> **核心源码**：`src/robotics_kernels/common/psi_fused.py`、`src/robotics_kernels/common/qk_rope.py`、`src/robotics_bench/optimizations/psi0.py`  
> **核心效果**：在 Ψ₀（Qwen3-VL-2B + 6L 双流 DiT 10 步去噪）中，单靠合并投影 + 原生 GQA + 单遍 Attention 前处理融合，直接消除 **56 次 `repeat_interleave` + 180 次 `torch.cat` 拷贝**；在 RTX 6000 Ada（`graph-first`）上合计净省 **`-18.45 ms`**（`projection_fusion -9.57 ms` + `rope -8.88 ms`），在 Jetson AGX Thor 上净省 **`-7.28 ms`**。

---

## 一、问题背景：Attention 前后的“隐形碎片风暴”

在多模态 VLA / Diffusion 模型中，Attention 本身由 FlashAttention / cuDNN SDPA 加速，但 **GEMM 之后、SDPA 之前** 往往充斥着大量碎片化 PyTorch 操作。以 Ψ₀ 为例，原版前向一次推理包含 3 类典型热点浪费：

1. **Language 28 层 GQA 的 56 次 `repeat_interleave` 拷贝**：Qwen3-VL-2B 是 `16Q / 8KV` 分组查询注意力，原版在 SDPA 前对 K、V 各调一次 `repeat_interleave(2, dim=1)`，28 层触发 **56 次** `index_select`/`copy_kernel`；加上每层分离的 `q_proj/k_proj/v_proj → reshape → q_norm/k_norm → transpose → apply_rope`，光注意力准备就超过 200 次小 kernel 发射。
2. **Vision 24 层的 6 步碎片重排**：`qkv.reshape(seq, 3, H, D).permute(1, 0, 2, 3).unbind(0)` 再接 `apply_rope` 和三次 `.transpose(0, 1).unsqueeze(0)`。
3. **Action DiT 6 层 × 10 步的 180 次 `torch.cat` 拷贝 + 死分支计算**：双流 DiT 每步每层都要把 Action 流的 `(qa, ka, va)` 和 Obs 流的 `(qo, ko, vo)` 分别 `reshape → transpose → torch.cat(..., dim=2)`，共触发 **`6 × 10 × 3 = 180` 次 `catarray` 全局内存拷贝**；同时第 5 层（`context_pre_only=True`）仍白算了会被丢弃的 `add_q_proj`。

---

## 二、优化 1：Language 单遍 `QKV-Split + Q/K RMSNorm + RoPE + GQA BHSD` + 原生 GQA SDPA

### 优化前
```python
# 每层 3 次独立 GEMM + 多次 Norm/RoPE/Transpose 落盘 + 2 次 repeat_interleave 拷贝
q = attn.q_norm(attn.q_proj(x).reshape(B, S, Hq, D)).transpose(1, 2)
k = attn.k_norm(attn.k_proj(x).reshape(B, S, Hkv, D)).transpose(1, 2)
v = attn.v_proj(x).reshape(B, S, Hkv, D).transpose(1, 2)
q, k = apply_rope(q, k, cos.unsqueeze(1), sin.unsqueeze(1))
k = k.repeat_interleave(num_kv_groups, dim=1)  # 拷贝 #1
v = v.repeat_interleave(num_kv_groups, dim=1)  # 拷贝 #2
y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
```

### 优化后核心代码（`src/robotics_kernels/common/psi_fused.py` + `psi0.py`）

1. **加载期合并权重**：把 `q_proj / k_proj / v_proj` 拼接为单个 `merged_qkv`，减少 2/3 GEMM 启动并只读输入一次；
2. **1 遍 Triton kernel 完成全部前处理**（`fused_qkv_rmsnorm_rope_gqa_bhsd`）：

```python
@triton.jit
def _qkv_rmsnorm_rope_gqa_bhsd_kernel(
    QKV, QW, KW, COS, SIN, Q_OUT, K_OUT, V_OUT,
    SEQ, HQ: tl.constexpr, HKV: tl.constexpr,
    D: tl.constexpr, HALF: tl.constexpr, EPS: tl.constexpr,
):
    bt = tl.program_id(0)
    b, t = bt // SEQ, bt % SEQ
    h = tl.program_id(1)
    offs = tl.arange(0, HALF)
    q_dim, kv_dim = HQ * D, HKV * D
    row_base = bt * (q_dim + 2 * kv_dim)

    c0 = tl.load(COS + (b * SEQ + t) * D + offs).to(tl.float32)
    c1 = tl.load(COS + (b * SEQ + t) * D + HALF + offs).to(tl.float32)
    s0 = tl.load(SIN + (b * SEQ + t) * D + offs).to(tl.float32)
    s1 = tl.load(SIN + (b * SEQ + t) * D + HALF + offs).to(tl.float32)

    # 1. Q head: RMSNorm (FP32归约 + 保留BF16截断) -> 寄存器内 half-split RoPE -> 直接写出 BHSD
    qb = row_base + h * D
    q0 = tl.load(QKV + qb + offs).to(tl.float32)
    q1 = tl.load(QKV + qb + HALF + offs).to(tl.float32)
    q_inv = tl.rsqrt((tl.sum(q0 * q0, axis=0) + tl.sum(q1 * q1, axis=0)) / D + EPS)
    q0 = ((q0 * q_inv).to(tl.bfloat16).to(tl.float32) * tl.load(QW + offs).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    q1 = ((q1 * q_inv).to(tl.bfloat16).to(tl.float32) * tl.load(QW + HALF + offs).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    q_out_off = ((b * HQ + h) * SEQ + t) * D
    tl.store(Q_OUT + q_out_off + offs, (q0 * c0 - q1 * s0).to(tl.bfloat16))
    tl.store(Q_OUT + q_out_off + HALF + offs, (q1 * c1 + q0 * s1).to(tl.bfloat16))

    # 2. K / V heads (仅 0..HKV-1): 同理一步写出 (B, HKV, S, D)
    if h < HKV:
        ...
```

3. **原生 GQA SDPA（零扩展拷贝）**：
```python
y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
```

> 同理，Vision 24 层采用 `fused_qkv_rope_bhsd` 将 `split + 2D RoPE + BHSD transpose` 压成 1 个 kernel；Cosmos DiT 采用 `src/robotics_kernels/common/qk_rope.py` 中的 `rmsnorm_rope_qk_bshd`，让每个 token 的 `cos/sin(freqs)` **只算一次并在全部 `H` 个头的 Q/K 间共享**。

---

## 三、优化 2：双流 DiT Joint QKV 零拷贝融合 + 末层死分支裁切

### 优化前
```python
# Action 流与 Obs 流各自 3 次线性投影 -> reshape/transpose -> 3 次 torch.cat 拷贝
q_all = torch.cat((qa, qo), dim=2)  # 第 5 层 context_pre_only 其实扔掉了 obs 输出，却仍算了 add_q_proj！
k_all = torch.cat((ka, ko), dim=2)
v_all = torch.cat((va, vo), dim=2)
```

### 优化后核心代码（`src/robotics_kernels/common/psi_fused.py`）

1. **末层死分支裁切**：打包第 5 层（`block.context_pre_only=True`）时，直接跳过 `add_q_proj`，仅拼接 `merged_obs_kv = _pack_linears((attn.add_k_proj, attn.add_v_proj))`；
2. **单遍双流联合重排**（`fused_joint_qkv_bhsd`，纯数据搬运，**100% Bit-Exact `torch.equal`**）：

```python
@triton.jit
def _joint_qkv_bhsd_kernel(
    AQ, OQ, Q_OUT, K_OUT, V_OUT,
    T_ACT, T_OBS, H: tl.constexpr, D: tl.constexpr, TRIM_OBS_Q: tl.constexpr,
):
    t = tl.program_id(0)      # 0 .. T_ACT + T_OBS - 1
    h = tl.program_id(1)      # 0 .. H - 1
    offs = tl.arange(0, D)
    dim = H * D
    t_total = T_ACT + T_OBS
    kv_off = (h * t_total + t) * D
    if t < T_ACT:
        base = t * (3 * dim) + h * D
        q_len = T_ACT if TRIM_OBS_Q else t_total
        q_off = (h * q_len + t) * D
        tl.store(Q_OUT + q_off + offs, tl.load(AQ + base + offs))
        tl.store(K_OUT + kv_off + offs, tl.load(AQ + base + dim + offs))
        tl.store(V_OUT + kv_off + offs, tl.load(AQ + base + 2 * dim + offs))
    else:
        to = t - T_ACT
        if TRIM_OBS_Q:
            base = to * (2 * dim) + h * D
            tl.store(K_OUT + kv_off + offs, tl.load(OQ + base + offs))
            tl.store(V_OUT + kv_off + offs, tl.load(OQ + base + dim + offs))
        else:
            base = to * (3 * dim) + h * D
            q_off = (h * t_total + t) * D
            tl.store(Q_OUT + q_off + offs, tl.load(OQ + base + offs))
            tl.store(K_OUT + kv_off + offs, tl.load(OQ + base + dim + offs))
            tl.store(V_OUT + kv_off + offs, tl.load(OQ + base + 2 * dim + offs))
```

同时在 Language MLP 路径配套加入 `fused_residual_rmsnorm`（1 遍同时输出精确 BF16 残差与归一化结果）与 `fused_swiglu`（直接消费合并的 `merged_gate_up`）。

---

## 四、优化前后对比与实测收益

> **测量口径**：Ψ₀ (36-D Decoupled-WBC)，`weights: random_init_timing_only`，`warmup=5, repeats=15` 中位数（在已开启 `condition_cache + cuda_graph` 的 `graph-first` 阶梯下，剥离 CPU 发射干扰测得纯 GPU 收益）。

| 硬件平台 | 阶梯变化 | 总 GPU 耗时变化 | 本步净降 | 各阶段精准归因 | 数值误差 (`MaxAbsDiff`) |
| --- | --- | ---: | ---: | --- | ---: |
| **RTX 6000 Ada**<br>(`SM8.9`, 142 SMs) | `B1 → B2 (+projection_fusion)` | `88.97 → 79.41 ms` | **`-9.57 ms`** | Lang `24.18 → 20.00 ms` (-4.18)<br>DiT `52.26 → 47.43 ms` (-4.83) | `7.81e-03` *(仅合并 GEMM 1 ULP)* |
| **RTX 6000 Ada**<br>(`SM8.9`, 142 SMs) | `B2 → B3 (+rope)` | `79.41 → 70.52 ms` | **`-8.88 ms`** | Vision `12.64 → 11.82 ms` (-0.82)<br>Lang `20.00 → 13.76 ms` (**-6.24**) | `7.81e-03` *(零新增误差)* |
| **Jetson AGX Thor**<br>(`SM11.0`, 20 SMs) | `B1 → B2 (+projection_fusion)` | `66.02 → 62.76 ms` | **`-3.26 ms`** | Lang `18.81 → 17.74 ms` (-1.07)<br>DiT `39.15 → 36.92 ms` (-2.23) | `7.81e-03` |
| **Jetson AGX Thor**<br>(`SM11.0`, 20 SMs) | `B2 → B3 (+rope)` | `62.76 → 59.64 ms` | **`-3.12 ms`** | Vision `8.08 → 7.11 ms` (-0.97)<br>Lang `17.74 → 15.57 ms` (**-2.17**) | `7.81e-03` *(零新增误差)* |

最终在完整 `lossless` Profile 中，全模型的 `Copy/Mem` 桶被压到仅 **`0.98 ms`（Thor 1.7%）** / **`1.21 ms`（Ada 3.5%）**，彻底消除了 236 次隐式张量拷贝。

---

## 五、可迁移经验总结

1. **遇到 `repeat_interleave` 和 `torch.cat` 立即报警**：在 Transformer/DiT Profiler 的 `Copy/Mem` 桶里，这两类操作几乎总是头号无损肥肉；
2. **数据重排融合是免费的 Bit-Exact 加速**：像 `fused_joint_qkv_bhsd` 这样不含浮点归约的跨张量写入核，不仅消除 180 次拷贝，还能做到 `torch.equal` 严格逐比特一致；
3. **权重合并要放在融合与量化之前**：先合并 `QKV` / `Gate+Up`，下游的 `fused_qkv_*`、`fused_swiglu` 与后续低精度量化才能共用同一份宽 GEMM。
