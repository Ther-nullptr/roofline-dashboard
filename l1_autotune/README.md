# L1 单算子自动调优

[测量流程与试错记录](docs/ada-agent-guided.md) · [Ada 逐点对照](docs/ada-comparison.csv) · [看板结果](https://github.com/Ther-nullptr/roofline-dashboard/pull/9)

L1 从真实前向采集算子及其输入，为每个计算合同选一个实现。**Native** 给出原生工具基线。**Agent-guided Extended** 由 Agent 在搜索前分配范围和预算，在候选发现后审查一次覆盖并决定是否补搜。两组共用验数、计时和选优程序。每次运行同时输出 Strict 和 Loose 两档结果。

在 Ada 已有的 48 个矩阵合同上，Agent-guided Extended 相对历史 Native 的吞吐几何平均提升为 **Strict 1.88%、Loose 2.25%**。两次运行的调优代码有变化，数字描述整套流程的结果。逐点数据和统计范围见[实验说明](docs/ada-agent-guided.md)。

## 架构和搜索边界

| 环节 | 输入与职责 | 主要入口 |
| --- | --- | --- |
| 能力与采集 | 探测设备资源、工具能力及缺项。按真实调用的阶段、形状、布局、编码和工作区建立合同 | [hardware](hardware.py)、[models](models/capture.py)、[contracts](contracts.py) |
| 两次决策 | Agent 通过 CLI 提交初始策略，读取覆盖和成本，再决定补搜范围。程序登记决策、续查未完成部分并冻结候选池 | [policy](policy.py)、[guidance](guidance.py)、[pipeline](pipeline.py) |
| 候选发现 | 工具按合同发现实现。记录缺模板、零推荐、编译错误、合法数与已用预算 | [discovery](discovery.py)、[backends](backends/) |
| 跨工具竞争 | 在同一输入上短测，逐调用验数，合并两档入围者，交错计时并选代表 | [contest](evaluation/contest.py)、[qualification](evaluation/qualification.py)、[timing](evaluation/timing.py) |
| 冻结和回放 | 保存绑定和计时证据。按需回放模型，汇总看板，推理期间只查表 | [runtime](runtime/)、[dashboard](experiments/dashboard.py)、[points](evaluation/points.py) |

| 工具 | Native | Agent-guided Extended 可用的扩展 |
| --- | --- | --- |
| CUTLASS | 官方 Profiler 搜索已注册实例 | 选择额外的 Split-K 片数，按需补充编译官方 Universal 模板和调度变体，仍由 Profiler 搜索 |
| Triton | 上游 GEMM 配置交给 Autotune | 按阶段选择扩展的 `GROUP_M` 或受支持的 Split-K 配置，复用 JIT 产物 |
| cuBLASLt | 使用 Heuristic 推荐并做 AlgoCheck | 保留推荐，参考 NVIDIA [CustomFind](https://github.com/NVIDIA/CUDALibrarySamples/blob/main/cuBLASLt/Common/LtMatmulCustomFind.h) 查询算法能力，在检查上限内枚举合法组合，按游标续查 |

Agent 可以通过现有 CLI 传入策略文件或标准输入。程序按合同执行，Agent 不逐个投影指定赢家。调优中没有独立的 Agent 服务。

## 统一测量

1. 矩阵候选按实现去重，打乱分批。代表输入上通过基本验数后，用 CUDA Graph 预热 3 次、短测 5 次，跨工具按 P50 排名。
2. 每档按排名找两个通过全部真实调用的实现。失败时顺延，新候选补齐此前调用，已有验数可复用。
3. 合并两档入围者，去重后交错测 21 轮，单候选同样测 21 轮。按每档资格分别选优，差异不稳定或小于 1% 时保留并列，按 P50 选代表。
4. 计时从已打包的操作数开始，包含必要的初始化、归约和裸结果写回。外部编码、缩放和类型转换另计。矩阵吞吐按 `2MNK / P50 时间` 计算。

### 默认验数上限

浮点两项均须通过。表中依次为相对 L2 和归一化峰值误差，后者为最大绝对误差除以参考值的最大绝对值。

| 输入与裸 GEMM 输出 | Strict | Loose |
| --- | --- | --- |
| BF16 → BF16 | 0.15% / 0.60% | 0.45% / 0.90% |
| FP8、NVFP4 → FP32 | 0.045% / 0.09% | 0.45% / 0.90% |
| INT8、INT4 → INT32 | 抽样点精确匹配 | 抽样点精确匹配 |

两档保持相同的输入、累加和输出合同。浮点参考用 FP64 计算并按输出类型舍入，检查全输出有限性。整数用 INT64 参考。每个矩阵默认抽查 512 个位置，激活编码逐字节比较。FastAccum 可按工具设置，实际误差决定入选资格。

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

Triton GEMM 使用 [triton-lang/kernels](https://github.com/triton-lang/kernels)，将含 `kernels/` 的目录加入 `PYTHONPATH`。看板配置中的 `early_only` 保留上游早期剪枝，跳过性能模型。整数激活编码使用项目模板。可选的 `nvidia-matmul-heuristics` 只安排 Profiler 批次顺序。

## 运行一次对照

[看板工作负载](configs/roofline.json) 为四种精度共用。示例以诊断模式保留测量和绑定，使用不同的实验编号。命令在上述工作目录执行，结果为 JSON，进度写入标准错误。

### 采集和 Native 基线

```bash
ID="$(date -u +%Y%m%dT%H%M%SZ)"
CONFIGS="$L1_ROOT/l1_autotune/configs"
CFG="$CONFIGS/roofline.json"
NATIVE="runs/${ID}_native"
GUIDED="runs/${ID}_guided"

python3 -B -m l1_autotune probe --config "$CFG" --search guided_extended
python3 -B -m l1_autotune inspect --config "$CFG" --search guided_extended --name "${ID}_inspect"
python3 -B -m l1_autotune run --config "$CFG" --name "${ID}_native" --diagnostic
```

已有可比基线时可跳过 `run`。只检查少量合同可用 `run --functional --config "$CONFIGS/smoke.json"`。

### 第一次决策与候选发现

Agent 读取设备资源、工具缺项和真实合同，按工具、精度及阶段选择范围。`tools` 控制工具与参数，`budget` 可缩小总预算，`reason` 记录依据。`--reserve-s` 从发现阶段留出短测与验数预算，默认预留一半。[初始策略](configs/agent_initial.json) 记录 Ada 这次的决定，迁移时由 Agent 根据实际反馈重新制定。

```bash
python3 -B -m l1_autotune discover --config "$CFG" --name "${ID}_guided" \
  --policy "$CONFIGS/agent_initial.json" --diagnostic
python3 -B -m l1_autotune review "$GUIDED"
```

`discover` 完成后停在审查点。`review` 可重复读取各合同的导出数、异常、余量和成本，不提供速度排名。

### 第二次决策与统一竞争

Agent 决定是否继续尚未覆盖的范围。以下命令复现 Ada 的[补搜决策](configs/agent_supplement.json)。覆盖充分时，去掉 `--policy` 及其参数，直接执行 `compete "$GUIDED"`。两种调用只选一次。

```bash
python3 -B -m l1_autotune compete "$GUIDED" --policy "$CONFIGS/agent_supplement.json"
python3 -B -m l1_autotune verify "$GUIDED" --details --dashboard
python3 -B -m l1_autotune compare "$NATIVE" "$GUIDED"
```

- 补搜可加入此前未开启的合法工具范围，或为已有 CUTLASS 批次新增分片、提高 cuBLASLt 累计检查上限。程序复用已完成的工作，冻结后不能再改策略。中断时用 `resume "$GUIDED"` 续跑。
- `verify --dashboard` 离线读取矩阵决赛。`dashboard` 为 Loose，`strict.dashboard` 为 Strict。`--details` 展示合同和工具覆盖。检查 `missing`、`incomplete` 和 `coverage.errors`。
- `compare` 面向同一代码、设备、工具基础配置、预算和测量协议下的新对照。程序匹配真实合同、调用和输入，分档报告配对数和逐点吞吐比的几何平均。缺项留空。历史实验的复算见[逐点对照](docs/ada-agent-guided.md)。

## 看板回放和部署

生成模型投影和 Linear Core 的区间时，按精度在原设备上独立回放冻结结果。每个精度只采集缺失的区间。两档的模型绑定相同时复用回放。最后一条命令可离线汇总已有区间和方阵决赛记录。

```bash
for precision in BF16 FP8 INT8 INT4
do
  python3 -B -m l1_autotune dashboard "$GUIDED" --replay "$precision"
done
python3 -B -m l1_autotune dashboard "$GUIDED"
```

保留 `registration.json`、`results.jsonl`、`profiler/`、`artifacts/`、两档结果和回放区间。诊断模式只写 `diagnostic.json` 和 `diagnostic.strict.json` 作为绑定记录。需要部署时，在新实验的 `run` 或 `discover` 阶段省略 `--diagnostic`，生成 Loose 的 `lookup.json` 和 Strict 的 `lookup.strict.json`。`verify --execute` 在原设备上检查静态绑定。运行时按合同加载，缺项报错，查表期间不会触发搜索。
