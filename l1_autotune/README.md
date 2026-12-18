# l1_autotune 使用说明

`l1_autotune` 从 Meta-Llama-3-8B 的真实前向采集算子，用同一组输入比较候选实现，并在新进程中重放正式场赢家。部署时通过 `lookup.json` 加载已验证的实现。命令行和 Agent 共用 `python3 -B -m l1_autotune`，标准输出为 JSON，进度写入标准错误。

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

## 调优工具

| 工具 | 候选来源与排序 |
| --- | --- |
| CUTLASS | 官方 Profiler 的有效 Runtime 升序。通过同一构建的 Manifest 加载实例。可选的 `nvidia-matmul-heuristics` 只安排 Profiler 批次顺序。 |
| cuBLASLt | 按 Heuristic 推荐顺序逐项执行 AlgoCheck。`recommendations=auto` 在返回缓冲区填满时扩容。 |
| Triton | 矩阵使用 [triton-lang/kernels](https://github.com/triton-lang/kernels/tree/e16236ab73f0d4334d0752f9ee4fbc6b263431a6)，将含 `kernels/` 的目录加入 `PYTHONPATH`。按 Autotuner 的有效计时排序，复用已编译配置。整数激活编码用项目模板，部署时通过 CUDA Driver 加载 cubin。 |

默认的 Triton `early_only` 保留上游配置和早期剪枝，跳过性能模型。可选 `upstream` 调用原装调优入口，`auto` 遇到已知性能模型缺口时会记录原因并切换到早期剪枝。缺模板、零推荐和超时均在运行记录中列出。

## 先采集，再验证功能

每次 `inspect` 或 `run` 使用新编号。检查阶段按真实前向列出合同、调用次数、分块和工具适用性。共享 GPU 上只做功能检查。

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

## 正式调优与静态重放

在独占 GPU 上执行。下面的策略保留全部三个工具。省略 `--policy` 时使用[默认配置](configs/llama3.json)。切换设备、代码、资产或策略时使用新编号。

```bash
RUN="runs/${ID}_bf16"
PLAN='{"tools":{"cutlass":{},"cublaslt":{},"triton":{"pruning":"early_only"}}}'
printf '%s\n' "$PLAN" | python3 -B -m l1_autotune run --precision BF16 --policy - --name "${ID}_bf16"
python3 -B -m l1_autotune verify "$RUN" --details
python3 -B -m l1_autotune verify "$RUN" --dashboard --linear-core
python3 -B -m l1_autotune lookup "$RUN/lookup.json"
python3 -B -m l1_autotune verify "$RUN" --execute
```

- `--precision` 可选 BF16、FP8、INT8、INT4、NVFP4。默认 B1、2048 个 Prefill token、两个连续 Decode 步，共用 KV 缓存，Head 只计算末位。保留七个独立投影。需要额外标定方阵时，可用[扩展配置](configs/extended.json)。
- `--config` 指定工作负载、精度、工作区和数值要求。`--policy` 接受 `tools`、`budget` 和 `reason`，可以收窄工具、精度、阶段、算子族、搜索参数及预算。两项参数都接收 JSON 文件，至多一项可以从标准输入 `-` 读取。
- Agent 先使用 `probe` 和 `inspect` 核对环境、合同和可用工具。框架依据设备资源与工作区约束排除不可用配置。工作区上限 `workspace_mib` 默认取设备容量，实际分配受可用显存限制。
- 单次工具调用上限由 `tool_timeout_s` 指定，进程内的 Lt 调用无法按子进程超时机制中断。`search_s` 累计工具发现与验数前向的时间。候选或预算耗尽后停止提名。
- `run --diagnostic` 保留实测和进程内静态重放，跳过部署表发布。任务中断后用 `python3 -B -m l1_autotune resume "$RUN"` 继续原登记。当前登记格式为 schema 9，复现旧实验请使用对应源码快照。

## 计算与选型

矩阵输入已打包，计时含必要初始化、归约及原始结果写回。BF16 输出 BF16，FP8 和 NVFP4 输出 FP32，INT8 和 INT4 输出 INT32。NVFP4 的 K16 组缩放属于矩阵内部计算。在线激活编码单独选型，外部缩放和 BF16 写回在未融合 Linear 中执行。合并投影和融合留给后续阶段。

1. 按阶段、形状、布局、精度与工作区划分物理合同。同合同的 Q/O 等投影共用选型，各自记录模型内区间。标定方阵独立统计。
2. 每个工具沿原生排名逐调用验数，默认保留两个合格候选。FP8 常规累加和 FastAccum 优先各占一个，某个队列耗尽后另一队列可以补足。验数失败时自动补位，后加入者也须通过全部调用。矩阵默认抽查 512 个位置，整数用 INT64 参考，浮点用 FP64 参考并检查全输出有限性。FP8 代表输入的固定抽样与逐调用抽样共用一次输出。编码步骤逐字节核对。
3. 直接对合格候选预热 3 次，用 CUDA Graph 交错计时 21 轮。配对差值不稳定或相对差距不足 1% 时保留并列，按 P50 选代表。单个有效候选计时 7 次，只有固定 ATen 路径时免单项计时。独立 Decode 每样本在计时前扫描两倍 L2 容量。
4. 新进程重新采集输入，仅重放入选实现 7 次。P50 漂移超过 20% 时标记不稳定，保留原选型。完整模型还需在真实传播的输入上执行静态前向验证。回放不触发搜索。

## 读取结果

- `verify --details` 按合同列出工具证据。内部有效计时或 Lt 推荐按独立问题统计。实际提名 `nominated`、通过验数 `qualified`、正式计时 `timed` 和独立重放选中 `bound` 按阶段合同统计。请同时检查 `missing`、`incomplete` 和 `coverage.errors`。
- `verify --dashboard` 从已有样本提取方阵、投影和汇总。方阵用独立重放，投影用模型内区间。裸 GEMM 吞吐用 `2MNK / 时间` 计算，算术强度按逻辑输入输出字节计算。
- `verify --linear-core` 离线读取裸矩阵与未融合 Linear 的模型内实测区间。后者包含在线编码、外部缩放和写回。模型内 Decode 每 token 扫一次 L2，两个步骤按 token 取平均。投影之和不包含注意力等其他操作，不能代表整模型延迟。
- 保留 `registration.json`、`results.jsonl`、`profiler/` 和 `artifacts/` 供离线复核。`verify --execute` 在原设备上实际运行静态表。

推理使用 `lookup.json`、引用的产物和匹配的运行库。只加载可信二进制。[Table](runtime/__init__.py) 默认核对设备、运行时 ABI 和合同。缺项会报错，推理期间不触发调优。

```python
from l1_autotune.runtime import Table

table = Table("runs/<编号>/lookup.json")
run = table.bind(op, site)
output = run(*args)
```
