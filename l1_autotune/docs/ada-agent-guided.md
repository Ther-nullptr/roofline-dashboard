# 从真实前向到 Ada 的 36 个 Roofline 点

[看板数据和逐点结果](https://github.com/Ther-nullptr/roofline-dashboard/pull/9) · [固定版本的 JSON](https://github.com/Yunyi-06/roofline-dashboard/blob/89ec2e544a75ccd573ebdfc2e82b3a8627ce5ec9/backend/roofline.json) · [本分支使用说明](../README.md)

RTX 6000 Ada 的 36 个点均来自 2026-12-20 同一轮 **Agent-guided Extended / Loose** 实测。Agent 做两次决定，先定范围和预算，再根据工具反馈决定补搜。工具负责找实现，程序用相同输入验数、计时和选优。看板保留了本轮的全部升降。

## 先分清两个版本

| 环节 | 本分支可运行的 schema 13 | 本次分阶段实验 schema 16 |
| --- | --- | --- |
| 决策时机 | 启动前指定搜索范围，`run` 执行 | `discover` 完成后审查一次，`compete` 执行增量补搜并冻结候选 |
| 矩阵提名 | 每工具每档按工具排名找首个逐调用合格者 | 所有工具合并短测，各档按全局排名寻找两个逐调用合格者 |
| 矩阵决赛 | 多候选交错测 21 轮，单候选测 7 次 | 合并去重后统一测 21 轮，单候选相同 |

下面记录 schema 16 的测量方法和复盘。运行本分支请用 [README 中的命令](../README.md)。文末的复算示例只需要看板 JSON。

## 1. 确定测量对象

- **环境**　RTX 6000 Ada 有 142 个 SM、96 MiB L2。每个问题的工作区上限为 256 MiB。记录的运行环境为 PyTorch 2.7.1+cu126、CUDA Runtime 12.6、cuBLASLt 120604、nvcc 12.8.93、CUTLASS 3.5.1、Triton 3.3.1。
- **输入**　用 Meta-Llama-3-8B 和 WikiText-2，批量为 1，文本偏移参数为 3072。Prefill 处理 2048 个 token，随后沿用 KV 缓存连续 Decode 两步。每步有 32 层 × 7 个线性投影和 1 个输出头，共 225 次 GEMM。输出头只算最后一个 token。
- **分组**　阶段、形状、布局、数据类型、编码与工作区等条件相同的调用共用一个计算合同。每档精度有 Prefill 和 Decode 各 5 组（Q/O、K/V、Gate/Up、Down、Head），另加 4096³ 和 8192³ 两个标定方阵。四档精度共 48 个矩阵合同。加上编码等其他操作，两档误差标准各覆盖 93/93 个合同。

## 2. Agent 如何分配搜索预算

`probe` 提供资源和实际工具版本，`inspect` 可以核对合同与工具适用性。Native 使用 CUTLASS Profiler 的已注册实例、cuBLASLt Heuristic 推荐和 Triton 上游配置。本轮显式开启 Extended，允许扩充官方模板实例、按 CustomFind 查询能力并扩展 Autotune 配置。

登记的搜索上限为 18 小时，给后续统一短测和逐调用验数预留 9 小时。单个物理问题的一次工具调用上限为 2 小时。等待审查的时间计入墙钟，单独记录，不占搜索预算。

| 工具 | 第一次决策及依据 | 候选发现后的第二次决策 |
| --- | --- | --- |
| CUTLASS Profiler | 按 128×128 的分块估计，多数 Prefill 矩阵已有足够多的线程块，常规 Split-K 先取 1、2。单行 Decode 约有 8–112 块，先取 1、2、4、8、16。两阶段都保留扩展调度实例。 | INT4 仅有 CUTLASS 导出。Lt 返回状态 15，未得到算法 ID，Triton 缺少原生矩阵模板。仅对 5 个 INT4 Decode 合同追加 3、6、12、24、32 片。 |
| cuBLASLt | 保留全部推荐。按问题和累加模式分配能力检查次数，BF16 为 8192，FP8、INT8 各 4096，INT4 为 2048。 | BF16、FP8 Prefill 各有 25、70 条算法 ID 尚未查完。将这两组累计上限提高到 16384，从原游标继续。INT8 无未完成 ID。 |
| Triton Autotune | 用 `early_only` 保留资源和流水级剪枝，跳过性能预测。Prefill 用上游配置，Decode 保留扩展。只关闭 Triton 的 FP8 FastAccum，其他工具独立处理。 | 本轮没有新的可用模板或可续查范围，沿用首轮配置。 |

工作区限制要结合实现看。8192² 个 FP32 元素恰好占 256 MiB，多片并行归约若需每片一个这样的缓冲区就会超限。串行 Split-K 的暂存要求不同，按实际实例核对。

审查只看覆盖、异常、剩余游标和成本。程序执行 5 批 CUTLASS、14 批 Lt 增量搜索，复用已有证据，随后冻结候选池。统一短测开始后，Agent 不再根据速度改范围。48 个合同均找到候选，部分算法的能力枚举仍有余项。

## 3. 统一验数、计时与冻结

1. **短测。** 同一合同内按实现去重，随机分批，预热 3 次。代表输入通过基本验数后，用 CUDA Graph 测 5 次，合并各工具按 P50 排名。
2. **逐调用验数。** 每档从头寻找两个在全部真实调用上合格的实现。失败就顺延，新候选补齐此前调用。每个矩阵抽查至多 512 个位置。整数与 INT64 参考精确匹配。浮点用 FP64 参考并按输出类型舍入，同时检查整个输出有限。Strict 和 Loose 约束同一份编码输入上的实现误差，阈值见 [验数表](../README.md#默认验数上限)。量化对模型质量的影响需要另测。
3. **决赛。** 合并两档合格者，去重后交错测 21 轮。Prefill 用热缓存，Decode 在计时区间外先扫描两倍 L2。各档按实际验数资格独立选优，差异不稳定或小于 1% 时保留并列，按 P50 取代表。
4. **冻结与重放。** 确定绑定后，在新进程里用相同输入重放。此时关闭搜索。本轮使用诊断模式，留下两档绑定和计时证据，未发布部署 LUT。

工具按独立问题和批次共导出 46,777 条记录，含非矩阵操作。按阶段合同复用、去重后，49,895 个矩阵候选完成短测，110 个进入矩阵决赛。两种计数单位不同。补搜新增 2,634 个短测候选，其中 1 个进决赛，最终两档均未选中。Loose 的 48 个代表中，CUTLASS 占 32 个，cuBLASLt 占 16 个。

从启动发现到竞争结束，墙钟为 44 分 57 秒，包含约 169 秒审查等待。发现、增量补搜、统一竞争各阶段工作进程累计耗时约 1487、110、899 秒。随后约 75 秒的看板回放另计。

## 4. 从 48 个矩阵合同到 36 个展示点

横轴用逻辑运算量除以输入输出字节数。纵轴从打包好的操作数开始，包含必要的初始化、归约和裸结果写回。BF16 输出 BF16，FP8 输出 FP32，整数输出 INT32。外部编码、缩放和类型转换另计。

| 展示组 | 四档共计 | P50 时延的来源 |
| --- | ---: | --- |
| 4096³、8192³ | 8 | 各用冻结代表在 21 轮决赛中的中位数 |
| Prefill Q、O、Gate、Down 和 Decode Q | 20 | 在模型中回放 7 轮。每个 Prefill 投影有 7 × 32 个样本，Decode Q 有 7 × 2 × 32 个样本。Q 和 O 共用绑定，分别取样。 |
| Prefill、Decode Linear Core | 8 | 每轮先按步累加 225 个裸 GEMM 的时间，Decode 再对两步取均值，最后对 7 轮取中位数。吞吐分子用每步总运算量。 |

Ada 的 36 个点取自 **Loose**，逐点 Roofline 达成率的算术平均为 **82.14%**。例如 BF16 4096³ 的运算量是 `2 × 4096³`，P50 为 1.096256 ms，换算为 125.37 TFLOP/s。计算峰值按本轮 SM 频率众数 915 MHz 与参考 2505 MHz 的比例折算，得到 133.03 TFLOP/s。该点受算力限制，达成率约 94.2%。带宽保持 960 GB/s，INT4 计算峰值为推导值。

在检出 [看板数据提交](https://github.com/Yunyi-06/roofline-dashboard/commit/89ec2e544a75ccd573ebdfc2e82b3a8627ce5ec9) 的仓库根目录运行下面的代码，可以从逻辑字节和时延重新计算各点。浮点列单位是 TFLOP/s，整数列单位是 TOPS。

```python
import json
from pathlib import Path

devices = json.loads(Path("backend/roofline.json").read_text())["devices"]
ada = next(d for d in devices if d["hardware"]["id"] == "nvidia-rtx-6000-ada")
spec = ada["ceilings"]["official"]
freq = ada["ceilings"]["frequency_scale"]
for dtype, points in ada["operators"].items():
    peak = spec["precisions"][dtype]["roof_tflops"] * freq["sm_mhz"] / freq["boost_mhz"]
    for p in points:
        ai = p["ops"] / p["operand_bytes"]
        rate = p["ops"] / p["p50_ms"] / 1e9
        roof = min(peak, spec["bandwidth_gbs"] * ai / 1000)
        print(dtype, p["name"], f"{rate:.4f}", f"{rate / roof:.1%}")
```

## 5. 剪枝保留了哪些历史优胜配置

候选池冻结后，按合同和实现标识将 12 月 18 日 Extended 的 48 个独立矩阵与本轮短测名单对齐。Strict 和 Loose 两档的 **48 个合同均保留了至少一个历史并列领先者**。

若只看上次最终选定的代表，两档各确认有 2 个被剪掉。FP8、INT4 的 Prefill Head 分别使用串行 Split-K 8、6，超出了本轮常规 Prefill 仅取 1、2 片的范围。输出头实际只有一行，后续可以按有效行数和网格大小分组。Strict 另有 2 项 cuBLASLt 配置标识变化，无法确认是否为同一实现。

各行都先逐点计算“本轮吞吐 / 对照吞吐”，再取几何平均并减 1。

| 对照 | 点数和口径 | Strict | Loose |
| --- | --- | ---: | ---: |
| 12 月 18 日 Extended 固定决赛池重选 | 36 个展示点 | +0.01% | +0.47% |
| 12 月 18 日 Extended 单算子决赛 | 48 个独立矩阵 | −0.24% | −0.24% |

[原看板](https://github.com/Ther-nullptr/roofline-dashboard/blob/4602c3bf2a51e939b5285ea84096576243d4548e/backend/roofline.json) 汇集了历轮重放的最高汇总吞吐。换成同一轮 Loose P50 后，32 个点上升、4 个下降，几何平均变化为 **+6.84%**。例如 INT4 Decode-Q 从 1.5344 降到 1.1703 TOPS。统计量、部分输出类型与流量边界都发生过变化，这个数字只描述页面读数的变化。

要评估 Agent 节省了多少搜索时间，还需在同一硬件、工具链、工作负载、总预算和计时协议下，独立重复固定 Extended 和分阶段 Extended。此次沿用已有历史对照。

## 6. 之前的试错如何改变了测量方法

| 遇到的问题 | 核对结果 | 对后续实验的影响 |
| --- | --- | --- |
| Ada 上 CUTLASS 并行 Split-K 有 18 次请求失败 | 虽有目标 GEMM，构建还缺配套的 FP32 中间输出和归约实例。补齐构建后，6 次 BF16 请求得到 765 个可绑定组合，最终无并行方案入选。 | 搜索前分别核对主算子、归约注册和工作区。可绑定与最终入选分开统计。 |
| Thor 上 cuBLASLt Algo 67 枚举成本异常 | 33 组问题在 13.1 下做了 412,599,264 次 AlgoCheck，合法数为零。只换头文件仍复现。换到 13.4 运行库后，Tile 和 Stages 列表为空，仅检查 66 次，仍无合法项。 | 记录实际加载的运行库、检查次数、合法数和未完成游标。版本差异通过探测和预算处理，保留其他环境的搜索机会。 |
| 两种 FP8 累加模式重复占用决赛席位 | Thor 运行库明确提示该选项无效，两组配置及工作区一致。两个 FP8 合同的 Lt Extended 短测从 5,138 项减至 2,569 项。Ada 缺少同等证据。 | 只在有实机证据的环境合并等价配置。 |
| 独立 GEMM 合格，整表回放仍超差 | 早期 Ada FP8 Loose 在第 29 层 Q 投影上相对 L2 为 0.47888%，超过 0.45%。峰值误差 0.877953% 仍在 0.90% 内。 | [早期重选实验](https://github.com/Ther-nullptr/roofline-dashboard/pull/6#issuecomment-7847748972) 仅在原决赛池内补位，再验证完整前向。保留两项误差和真实回放，避免独立验数掩盖传播后的失败。 |
