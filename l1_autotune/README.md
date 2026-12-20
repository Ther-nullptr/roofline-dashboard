# l1_autotune 使用说明

`l1_autotune` 从 Meta-Llama-3-8B 的真实前向采集算子，用同一组输入比较候选实现，并在新进程中重放正式场赢家。部署时按所选误差档加载静态表。命令行和 Agent 共用 `python3 -B -m l1_autotune`，标准输出为 JSON，进度写入标准错误。

**测量实例**　[从真实前向到 Ada 的 36 个 Roofline 点](docs/ada-agent-guided.md) 记录了 Agent 两次决策、选核与回放、逐点复算和早期试错。该实验使用分阶段的 schema 16，下面的命令对应本分支的 schema 13。

## 两个独立的选择

**Native / Extended 决定从哪里找实现。Strict / Loose 决定哪些实现满足误差要求。** 一次搜索同时得到两档结果。比较搜索空间时，保持设备、输入、预算和计时协议一致，分别跑一次 Native 和 Extended，再在同一误差档内比较。

### 搜索空间

| 工具 | Native（默认） | Extended 额外开放的范围 |
| --- | --- | --- |
| CUTLASS | 官方 Profiler 搜索已注册实例，按有效 Runtime 排名，通过同一构建的 Manifest 加载 | 为常规实例增加 Split-K 3、6、12、24，补充编译官方 Universal 模板的 Identity 1/2/4 和 Stream-K 变体，仍交给 Profiler 测量 |
| Triton | 上游 GEMM 配置由 Autotune 计时，复用 `configs_timings` 和 JIT 产物 | 单分片扩展 `GROUP_M`，对支持清零和归约的 FP8→FP32、INT8→INT32 配置扩展 Split-K |
| cuBLASLt | Heuristic 推荐经过 AlgoCheck 后在代表输入上实测 | 保留推荐，参考 NVIDIA [CustomFind](https://github.com/NVIDIA/CUDALibrarySamples/blob/main/cuBLASLt/Common/LtMatmulCustomFind.h) 查询算法能力，枚举 Tile、Stages、Split-K、归约、Swizzle 和 Custom Option，检查、去重后实测 |

Extended 需要显式开启。缺模板、零推荐或预算耗尽都会记入结果。扩展范围受设备资源、工作区、工具版本及构建结果限制，不能据此假定搜全或保证加速。

### 默认验数上限

浮点两项均须通过。表中依次为相对 L2 和归一化峰值误差，后者为最大绝对误差除以参考值的最大绝对值。

| 输入与裸 GEMM 输出 | Strict | Loose |
| --- | --- | --- |
| BF16 → BF16 | 0.15% / 0.60% | 0.45% / 0.90% |
| FP8、NVFP4 → FP32 | 0.045% / 0.09% | 0.45% / 0.90% |
| INT8、INT4 → INT32 | 抽样点精确匹配 | 抽样点精确匹配 |

两档保持相同的输入、累加和输出合同。浮点参考用 FP64 计算并按输出类型舍入，检查全输出有限性。整数用 INT64 参考。每个矩阵默认抽查 512 个位置，激活编码逐字节比较。FastAccum 可按工具设置，实际误差决定入选资格。

## 从工具排名到静态表

1. Agent 通过 `probe` 和 `inspect` 核对硬件和真实调用，选择工具、搜索范围和预算。程序按阶段、形状、布局、编码和工作区等条件分组。同一合同的投影共用选型，分别记录模型内区间。
2. 各工具内部独立排名。cuBLASLt 用 3 次预热和 7 次测量的 P50 排名。每工具每档沿排名找首个通过全部真实调用的实现，失败按序补位，补入者须补齐此前调用。相同实现共享验数。
3. 合并两档提名并去重。在同一代表输入上预热 3 次，用 CUDA Graph 交错计时 21 轮，单候选测 7 次。跨工具只用统一计时。每档根据所有决赛候选的验数记录重新判断资格，Strict 合格者也参与 Loose 竞争。配对差异不稳定或差距小于 1% 时保留并列，按 P50 选代表。
4. 新进程重新采集输入，重放赢家 7 次。两档赢家相同时共用结果。完整静态前向若出现浮点矩阵误差超限，仅在失败档、失败合同内排除该实现，按原决赛记录补位，从头验证前向。复用已有重放，只补缺失的重放。候选耗尽则记录缺项，加载或形状错误直接报告。
5. 正式运行生成 Loose 的 `lookup.json` 与 Strict 的 `lookup.strict.json`。运行时只加载已绑定实现，缺项报错，静态执行不会触发搜索或改写绑定。

## 准备环境

从仓库根目录执行以下离线检查。缺少 CUDA 时，`probe` 仍可列出请求范围和缺失的依赖。

```bash
python3 -B -m unittest discover -s l1_autotune/tests
python3 -B -m l1_autotune --help
python3 -B -m l1_autotune probe --precision BF16
```

实机运行需要 Linux、CUDA 版 PyTorch、CUDA Toolkit、C++17 编译器以及 Transformers、Accelerate、Safetensors、PyArrow 和 NumPy。准备本地 Meta-Llama-3-8B 模型目录（含 safetensors 权重、配置和分词器）及带 `text` 列的 WikiText-2 test Parquet。

在仓库根目录设置环境变量，把尖括号内的内容替换为本机值。在仓库外保存实验，避免提交本机资产路径、设备标识和二进制文件。

```bash
export L1_ROOT="$PWD"
export PYTHONPATH="$L1_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES='<目标 GPU>'
export CUDA_HOME='<CUDA Toolkit 目录>'
export PATH="$CUDA_HOME/bin:$PATH"
export L1_MODEL='<模型目录的绝对路径>'
export L1_WIKITEXT='<Parquet 文件的绝对路径>'
export L1_CUTLASS='<CUTLASS 源码目录>'
export L1_PROFILER='<cutlass_profiler 的绝对路径>'
export L1_CUTLASS_LIBRARY='<对应 libcutlass.so 的绝对路径>'
export LD_LIBRARY_PATH="$(dirname "$L1_CUTLASS_LIBRARY"):$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export L1_WORK='<仓库外工作目录的绝对路径>'
mkdir -p "$L1_WORK" && cd "$L1_WORK"
```

Triton GEMM 使用 [triton-lang/kernels](https://github.com/triton-lang/kernels/tree/e16236ab73f0d4334d0752f9ee4fbc6b263431a6)，将含 `kernels/` 的目录加入 `PYTHONPATH`。默认 `early_only` 保留上游早期剪枝，跳过性能模型。整数激活编码使用项目模板。可选的 `nvidia-matmul-heuristics` 只安排 Profiler 批次顺序。

## 先采集，再验证功能

每次 `inspect` 或 `run` 使用新编号。检查阶段按真实前向列出合同、调用次数、分块和工具适用性。

```bash
ID="$(date -u +%Y%m%dT%H%M%SZ)"
CFG="$L1_ROOT/l1_autotune/configs/smoke.json"
python3 -B -m l1_autotune probe --config "$CFG"
python3 -B -m l1_autotune inspect --precision BF16 --name "${ID}_inspect"
python3 -B -m l1_autotune verify "runs/${ID}_inspect"
python3 -B -m l1_autotune run --functional --config "$CFG" --name "${ID}_smoke"
python3 -B -m l1_autotune verify "runs/${ID}_smoke" --details
```

[功能配置](configs/smoke.json) 每个阶段每类取一个合同，单分片，Lt 最多请求四项。原生工具可能计时。新进程重新采集、按指纹核对代表输入、检查导出实现及 CUDA Graph。查看 `validated`、`sources` 和 `failures`。功能检查不做跨实现排名，也不生成部署表。

## 运行与对比

在同一张独占 GPU 上分别运行两种搜索。以下示例使用 BF16。省略 `--precision` 时使用[默认配置](configs/llama3.json)中的精度列表。

```bash
for MODE in native extended
do
  python3 -B -m l1_autotune run --precision BF16 --search "$MODE" --name "${ID}_$MODE"
done
RUN="runs/${ID}_native"
python3 -B -m l1_autotune compare "$RUN" "runs/${ID}_extended"
python3 -B -m l1_autotune verify "$RUN" --details --dashboard --linear-core
python3 -B -m l1_autotune lookup "$RUN/lookup.json"
python3 -B -m l1_autotune lookup "$RUN/lookup.strict.json"
python3 -B -m l1_autotune verify "$RUN" --execute
```

- `--config` 指定工作负载、工作区和数值要求。默认 B1、2048 个 Prefill token、两个连续 Decode 步，共用 KV 缓存，Head 只计算末位。标定方阵需单独设置 `calibration_sizes`，例如 `[4096,8192]`。[extended.json](configs/extended.json) 现在只开启扩搜。
- `--policy` 可收窄工具、精度、阶段、算子族、参数及预算。与 `--config` 一样接收 JSON 文件，只有一项可以从标准输入 `-` 读取。需要禁用某工具的 FP8 快速累加时，在对应工具下设置 `"fast_accum":"off"`。两轮对照保持相同策略。
- 单次工具调用上限由 `tool_timeout_s` 指定，进程内的 Lt 调用无法按子进程超时机制中断。`search_s` 累计工具发现与验数前向的时间。
- `run --diagnostic` 可用于共享卡诊断，保留测量和进程内静态重放，不发布部署表。当前登记格式为 schema 13。用 `python3 -B -m l1_autotune resume "$RUN"` 恢复同一环境下的中断任务。变更代码、环境或配置后另开实验。

## 计时边界

矩阵输入已打包。裸 GEMM 计时包含必需的初始化、归约和原始结果写回。NVFP4 的 K16 组缩放属于矩阵内部计算。在线激活编码独立选型，外部缩放和 BF16 写回在未融合 Linear 内执行。仅裸 GEMM 使用 `2MNK / 时间`，未融合 Linear 单列耗时。独立 Decode 每个样本计时前扫描两倍 L2 容量，模型内 Decode 每个 token 开始前扫描一次。

## 复用已有决赛记录

```bash
python3 -B -m l1_autotune reselect "$RUN" --name "${ID}_reselect"
python3 -B -m l1_autotune verify "runs/${ID}_reselect" --dashboard
```

`reselect` 从 schema 11–13 的原始双档账本新建诊断目录，按当前 BF16 Strict 阈值重选。需保留原目录及其二进制产物。它复用原决赛池和计时，绑定未变且通过验证时沿用原模型区间，变更时只补测裸 GEMM 看板区间。结果仅反映已有决赛池的覆盖，不发布部署表。

## 读取结果

- `compare` 离线检查设备、资产、输入和测量口径，按精度、档位和匹配点计算 Native P50 / Extended P50。大于 1 表示 Extended 更快。缺项保留为空。检查 `coverage.cutlass_build` 了解补充构建情况。
- `verify --dashboard` 的 `dashboard` 与 `strict.dashboard` 分别对应 Loose 和 Strict。Strict 缺项见 `strict.missing_by_precision`。看板从已有样本提取方阵、投影和汇总。方阵用独立重放，投影用模型内区间。裸 GEMM 吞吐用 `2MNK / 时间` 计算，算术强度按逻辑输入输出字节计算。
- `verify --details` 按合同列出工具证据。带内部计时的导出数 `ranked_times` 按独立问题统计，Lt 推荐和枚举规模另列。实际提名 `nominated`、通过验数 `qualified`、正式计时 `timed` 和独立重放选中 `bound` 按阶段合同统计。请同时检查 `missing`、`incomplete` 和 `coverage.errors`。
- `verify --linear-core` 离线读取裸矩阵与未融合 Linear 的模型内实测区间。后者包含在线编码、外部缩放和写回。模型内 Decode 每 token 扫一次 L2，两个步骤按 token 取平均。投影之和不包含注意力等其他操作，不能代表整模型延迟。
- 保留 `registration.json`、`results.jsonl`、`profiler/` 和 `artifacts/` 供离线复核。`verify --execute` 在原设备上实际运行静态表。

推理使用所选档的静态表、引用的产物和匹配的运行库。只加载可信二进制。[Table](runtime/__init__.py) 默认核对设备、运行时 ABI 和合同。缺项会报错，推理期间不触发调优。

```python
from l1_autotune.runtime import Table

table = Table("runs/<编号>/lookup.json")
run = table.bind(op, site)
output = run(*args)
```
