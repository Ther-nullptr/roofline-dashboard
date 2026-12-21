# L1 单算子自动调优

L1 从真实前向采集算子及其输入，为每个计算合同选一个实现。**Native** 给出原生工具基线。**Agent-guided Extended** 由 Agent 在搜索前分配范围和预算，在候选发现后审查一次覆盖并决定是否补搜。两组共用验数、计时和选优程序。每次运行同时输出 Strict 和 Loose 两档结果。

在选定的工作负载内保留 Native 的基础候选。Agent 只对额外扩展空间进行策略剪枝。已有发现可按合同复用，在统一竞争前补齐缺项。详见[搜索范围和证据复用](docs/ada-agent-guided.md)。

## 架构和搜索边界

| 环节 | 输入与职责 | 主要入口 |
| --- | --- | --- |
| 能力与采集 | 探测设备资源、工具能力及缺项。按真实调用的阶段、形状、布局、编码和工作区建立合同 | [hardware](hardware.py)、[models](models/capture.py)、[contracts](contracts.py) |
| 两次决策 | Agent 通过 CLI 提交初始策略，读取覆盖和成本，再决定补搜范围。程序登记决策、续查未完成部分并冻结候选池 | [policy](policy.py)、[guidance](guidance.py)、[reuse](reuse.py)、[pipeline](pipeline.py) |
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
4. 计时从已打包的操作数开始，包含必要的初始化、归约和裸结果写回。外部编码、缩放和类型转换另计。独立矩阵吞吐按 `2MNK / P50 时间` 计算。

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

实机运行需要 Linux、CUDA 版 PyTorch、CUDA Toolkit、支持所选工具的 C++ 编译器以及 Transformers、Accelerate、Safetensors、PyArrow 和 NumPy。准备本地 Meta-Llama-3-8B 模型目录（含 safetensors 权重、配置和分词器）及带 `text` 列的 WikiText-2 test Parquet。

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

下面的命令在仓库外的工作目录执行。先用同一份[工作负载](configs/roofline.json)探测精度，将选定范围写入本轮配置，供两组共用。实机日志和结果留在工作目录。

```bash
ID="$(date -u +%Y%m%dT%H%M%SZ)"
CONFIGS="$L1_ROOT/l1_autotune/configs"
CFG="$ID.json"
NATIVE="runs/${ID}_native"
GUIDED="runs/${ID}_guided"

python3 -B -m l1_autotune probe --config "$CONFIGS/roofline.json" --search guided_extended > "$ID-probe.json"
python3 -B - "$CONFIGS/roofline.json" "$ID-probe.json" "$CFG" <<'PY'
import json, sys
from pathlib import Path
base, probe, output = map(Path, sys.argv[1:])
cfg = json.loads(base.read_text())
scope = json.loads(probe.read_text())["precision_scope"]
print(scope)
if not scope["selected"]:
    raise SystemExit("先核对 Profiler 与目标精度，再指定 precisions")
cfg["precisions"] = scope["selected"]
with output.open("x") as stream:
    json.dump(cfg, stream)
PY
python3 -B -m l1_autotune inspect --config "$CFG" --search guided_extended --name "${ID}_inspect"
```

核对 `precision_scope` 和采集到的实际合同。显式 `precisions` 或 `--precision` 优先。自动选择依据本机 Profiler 的非计时枚举结果。FP8 和 NVFP4 的输入、输出和模板同时匹配时，保留可见的浮点路线，排除整数路线。其他设备按可见模板选择。缺少 Profiler 证据时，核对工具能力后向工作负载写入目标精度。

### Native 与首次发现

```bash
python3 -B -m l1_autotune run --config "$CFG" --name "${ID}_native" --diagnostic
python3 -B -m l1_autotune discover --config "$CFG" --name "${ID}_guided" \
  --policy "$CONFIGS/agent_initial.json" --diagnostic
python3 -B -m l1_autotune review "$GUIDED"
```

已有可比基线时可跳过 `run`。只检查少量合同可用 `run --functional --config "$CONFIGS/smoke.json"`。

[初始策略](configs/agent_initial.json)示范如何按精度和阶段分配扩展预算。工作负载限制工具、精度、工作区、计时协议和总预算。`--reserve-s` 为短测与验数留出时间，默认预留一半。`discover` 在候选发现结束时暂停，`review` 可反复查看各合同的缺项、导出数、耗时和预算余量。

### 审查与统一竞争

```bash
python3 -B -m l1_autotune compete "$GUIDED"
python3 -B -m l1_autotune verify "$GUIDED" --details --dashboard
python3 -B -m l1_autotune compare "$NATIVE" "$GUIDED"
```

若有未覆盖分片或未完成的算法检查，在上面的 `compete` 命令上追加 `--policy "$CONFIGS/agent_supplement.json"`。[示例](configs/agent_supplement.json)按阶段追加分片并提高检查上限。策略只提交一次。中断时用 `resume "$GUIDED"`。

`verify --dashboard` 读取独立矩阵结果，`compare` 对同一代码、设备、工具、预算和输入下的两组结果按合同配对。`missing`、`incomplete` 和 `coverage.errors` 分别报告缺项、未完成的精度和异常。

### 模型区间与部署

```bash
for precision in $(python3 -B -c 'import json,sys; print(*json.load(open(sys.argv[1]))["precisions"])' "$CFG")
do
  python3 -B -m l1_autotune dashboard "$GUIDED" --replay "$precision"
done
python3 -B -m l1_autotune dashboard "$GUIDED"
```

带 `--replay` 时仅采集缺失的模型区间，两档选核相同时共用区间。最后一条命令离线汇总方阵、投影和 Linear Core 的平均吞吐、最高吞吐及 P50 时延。

诊断模式写入 `diagnostic.json` 和 `diagnostic.strict.json`。部署实验在首次 `run` 或 `discover` 时省略 `--diagnostic`，生成 `lookup.json` 和 `lookup.strict.json`。用 `verify --execute` 检查静态绑定。运行时严格按合同查表，缺项直接报错。

[复用已有发现、核对工作区与复算指标](docs/ada-agent-guided.md)
