# 实例 3：从 Eager 反慢到 5 级单调阶梯——`condition_cache` 与分阶段 CUDA Graph 实测揭秘

> **所属原则**：[无损优化原则 1（循环不变量外提）与原则 4（零发射气泡 / CUDA Graph）](./01-lossless-optimization-principles.md)  
> **核心源码**：`src/robotics_bench/optimizations/psi0.py`、`src/robotics_kernels/common/fused.py`、`benchmarks/inference/bench_synthetic.py`  
> **核心效果**：揭示了一个极具启发性的系统现象——在 142-SM RTX 6000 Ada 上，Eager 模式下开启 Triton 逐点融合反而变慢 **`+5.40 ms`**，而先开 `condition_cache + cuda_graph` 后同一融合净赚 **`-11.05 ms`**；在 20-SM Jetson AGX Thor 上两种顺序则完全一致，全程严格单调（`85.58 → 57.27 ms` / `56.68 ms`）。

---

## 一、问题背景：为什么“写好了融合 kernel，一测反而变慢”？

很多工程师在做算子优化时都遇到过令人抓狂的现象：把 `y * (1 + scale) + shift` 和 `x + gate * y` 写成单遍 Triton kernel，单测微基准明明快了 2×，放进整模型一跑反而变慢了几毫秒！

在 Ψ₀ 的 10 步 Action DiT 去噪循环里，我们实测复现了完全相同的现象，并顺藤摸瓜挖出了 **两个底层根因**：
1. **循环内的 `.item()` 同步阻断 CUDA Graph**：原版去噪循环在 10 步里每步都执行 `dt = float((sigmas[idx + 1] - sigmas[idx]).item())` 并重复计算 `time_ins_embed` 与 6 层 AdaLN 调制 MLP——`.item()` 强制触发 CPU-GPU 同步，直接导致单独开启 `cuda_graph` 时**图捕获报错崩溃**（`CUDA error: operation failed due to a previous error during capture`）；
2. **高 SM 快卡的 Python Launch-Bound 陷阱**：在 142-SM RTX 6000 Ada 上，GPU 执行一个小型逐点算子只要几微秒，比 Python 调一次 Triton launcher 的 CPU 开销（~15–25 µs）还短！在 6 层 × 10 步循环里，多出 240 次 Python Triton wrapper 调用反而拖慢了整条链路——**直到 CUDA Graph 把 Python 调度彻底抹平，真正的 HBM 带宽节省才浮出水面**。

---

## 二、优化 1：去噪循环不变量外提（`condition_cache`）

### 优化前
每次调用 `action_header.sample()`，10 步 Euler 循环内每步都在重复执行：
- `sigmas` 构建 + `.item()` 同步；
- `header.time_ins_embed(timesteps[idx : idx + 1])`；
- 6 个 DiT 块的 `norm1_act.linear(silu(emb))`、`norm1_obs.linear(silu(emb))` 以及 `action_proj_out.adaLN_modulation(emb)`（共 `10 × 13 = 130` 次重复小 GEMM）。

### 优化后核心代码（`src/robotics_bench/optimizations/psi0.py`）

按 `(steps, dtype, device)` 预计算并缓存全部 10 步的 `(dt, gates, out_gates)`，主循环零同步直接查表（**100% Bit-Exact `MaxAbsDiff = 0.00e+00`**）：

```python
def _get_time_table(header, steps: int, dtype, device):
    key = (steps, dtype, device)
    if key in time_tables:
        return time_tables[key]
    sigmas = torch.linspace(1.0, 0.0, steps + 1, device=device, dtype=torch.float32)
    timesteps = sigmas[:-1] * float(header.cfg.train_diffusion_steps)
    prep = []
    for idx in range(steps):
        dt = float((sigmas[idx + 1] - sigmas[idx]).item())  # 仅首次缓存时同步一次！
        emb = header.time_ins_embed(timesteps[idx : idx + 1])
        if emb.ndim == 2:
            emb = emb.unsqueeze(1)
        gates = []
        for blk in header.transformer_blocks:
            ag = tuple(t.contiguous() for t in blk.norm1_act.linear(blk.norm1_act.silu(emb)).chunk(6, dim=-1))
            obs_coded = blk.norm1_obs.silu(emb)
            if blk.context_pre_only:
                obs_coded = obs_coded.to(dtype)
            og = tuple(
                t.contiguous()
                for t in blk.norm1_obs.linear(obs_coded).chunk(2 if blk.context_pre_only else 6, dim=-1)
            )
            gates.append((ag, og))
        out_gates = tuple(t.contiguous() for t in header.action_proj_out.adaLN_modulation(emb).chunk(2, dim=-1))
        prep.append((dt, gates, out_gates))
    time_tables[key] = prep
    return prep
```

---

## 三、优化 2：严格 Bit-Exact 逐点融合 + 三阶段独立 CUDA Graph

### 1. 保留原生 BF16 舍入边界的 `modulate` 与 `gated_residual`（`src/robotics_kernels/common/fused.py`）
```python
@triton.jit
def _modulate(X, S, H, OUT, T: tl.constexpr, D: tl.constexpr, SS: tl.constexpr, HS: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N
    x = tl.load(X + i, valid, 0)
    row, col = i // (T * D), i % D
    scale = tl.load(S + row * SS + col, valid, 0).to(tl.float32)
    shift = tl.load(H + row * HS + col, valid, 0).to(tl.float32)
    scale = (1.0 + scale).to(x.dtype).to(tl.float32)       # 显式保留 BF16 截断边界
    product = (x.to(tl.float32) * scale).to(x.dtype).to(tl.float32)
    tl.store(OUT + i, (product + shift).to(x.dtype), valid)
```
启动时传入 `enable_fp_fusion=False`，保证与原版 `y * (1 + scale) + shift` **逐比特一致**。

### 2. 三阶段独立 CUDA Graph 捕获（`src/robotics_bench/optimizations/psi0.py`）
分别为 `encode_vision`、`encode_language`、`sample_action_head`（整段 10 步去噪）捕获独立 `torch.cuda.CUDAGraph()`：
- 相比单一大图，**分三段捕获**既消除了全部 1000+ 次 Python kernel 发射开销，又完美保留了 `Vision / Language / Action DiT` 三阶段间的精确 CUDA Event 计时与按形状独立缓存能力。

---

## 四、实测对比：Ada vs Thor 上的两种无损阶梯顺序

我们在 `benchmarks/inference/bench_synthetic.py` 中将这一机制标准化为 `--lossless-ladder {off,progressive,graph-first}`，并在两张定位完全不同的 GPU 上完成了同一套 Ψ₀ (36-D) 实测（`weights: random_init_timing_only`，`warmup=5, repeats=15` 中位数）：

### 1. 顺序 A：`progressive`（工程推进顺序，`cuda_graph` 放最后）

| 挡位 | 开关组合 | RTX 6000 Ada (142 SMs, 动态频)<br>GPU ms (`vsOrig` / 本档净降) | Jetson AGX Thor (20 SMs, MAXN)<br>GPU ms (`vsOrig` / 本档净降) |
| --- | --- | ---: | ---: |
| **L0** | `original`（0 优化） | 127.92 (`1.000×`) | 85.58 (`1.000×`) |
| **L1** | `+ condition_cache` | 109.49 (`1.168×` / `-18.44`) | 68.98 (`1.241×` / **`-16.60`**) |
| **L2** | `+ projection_fusion` | 96.53 (`1.325×` / `-12.96`) | 65.23 (`1.312×` / `-3.74`) |
| **L3** | `+ rope` | 95.80 (`1.335×` / `-0.73`) | 61.69 (`1.387×` / `-3.54`) |
| **L4** | `+ modulation + gated_residual` | **101.19 (`1.264×` / `+5.40` 反慢!)** | 58.84 (`1.454×` / `-2.85`) |
| **L5** | `+ cuda_graph` (`lossless-bf16`) | **48.22 (`2.653×` / `-52.98` 断崖!)** | **57.27 (`1.494×` / `-1.58`)** |

### 2. 顺序 B：`graph-first`（严谨归因顺序，先开 `condition_cache + cuda_graph`）

| 挡位 | 开关组合 | RTX 6000 Ada (142 SMs, 动态频)<br>GPU ms (`vsOrig` / 本档净降) | Jetson AGX Thor (20 SMs, MAXN)<br>GPU ms (`vsOrig` / 本档净降) |
| --- | --- | ---: | ---: |
| **L0** | `original`（0 优化） | 139.40 (`1.000×`) | 85.58 (`1.000×`) |
| **B1** | `condition_cache + cuda_graph` | 88.97 (`1.567×` / **`-50.43`**) | 66.02 (`1.296×` / **`-19.56`**) |
| **B2** | `+ projection_fusion` | 79.41 (`1.756×` / **`-9.57`**) | 62.76 (`1.364×` / **`-3.26`**) |
| **B3** | `+ rope` | 70.52 (`1.977×` / **`-8.88`**) | 59.64 (`1.435×` / **`-3.12`**) |
| **B4** | `+ modulation + gated_residual` (`lossless-bf16`) | **59.47 (`2.344×` / `-11.05`!)** | **56.68 (`1.510×` / `-2.96`)** |

*(注：Ada 满频静载快照 `original 104.65 ms → lossless 34.82 ms (3.005×)`；上表为同进程动态频阶梯对照。)*

---

## 五、深度归因与可迁移结论

1. **为什么 Ada 在 `L4` 反慢 `+5.40 ms`，而 `B4` 却暴赚 `-11.05 ms`？**
   - 在高算力 142-SM Ada 上，Eager 模式下整条链路被 **CPU Python 发射速度**锁死，Triton 的 Python wrapper 发射比 C++ ATen 慢；一旦放进 CUDA Graph（`graph-first`），Python 发射 overhead 归零，`modulate + gated_residual` 省下的 240 次 HBM 读写立刻兑现为 **`-11.05 ms`** 真实 GPU 净收益！
2. **为什么 Thor 在两种顺序下都完美单调、且 `cuda_graph` 最后只多省 `1.58 ms`？**
   - 在 20-SM、~273 GB/s LPDDR5X 的 Thor 上，每个 GPU kernel 执行得足够长，GPU 队列始终饱满（`Wall - GPU` 全程仅 `0.03–0.06 ms`），完美藏住了 CPU 异步发射时间——因此每一项融合在 Eager 下就直接反映为纯粹的 LPDDR5X 带宽缩减。
3. **方法论铁律**：
   - **做任何 Triton 算子融合的端到端消融，务必先开 `cuda_graph`（`--lossless-ladder graph-first`）**，否则在高算力卡上极易因为 Eager 发射开销误杀真正有效的融合算子！
