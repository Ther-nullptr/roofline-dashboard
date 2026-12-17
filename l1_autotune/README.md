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

| 工具 | 运行前检查 |
| --- | --- |
| CUTLASS Profiler | 可执行文件与共享库应来自同一构建。按 CSV 中的有效时间排序，用 Manifest 加载同名实例。补编需要源码和 NVCC。 |
| CUTLASS EVT | 融合双缩放与 BF16 写回。需要所选源码树的 Python 前端、生成器和 CUDA Python。用 CUDAEventProfiler 测量，单列为 P1。 |
| cuBLASLt | 核对头文件与运行库版本。仅使用 Heuristic 推荐并执行 AlgoCheck。`recommendations=auto` 在返回数填满时扩容。 |
| Triton | 矩阵需要 [triton-lang/kernels](https://github.com/triton-lang/kernels/tree/e16236ab73f0d4334d0752f9ee4fbc6b263431a6)，将含 `kernels/` 的目录加入 `PYTHONPATH`。独立整数量化使用项目模板和 Triton Autotune。静态执行通过 CUDA Driver 加载 cubin。 |

可选的 `nvidia-matmul-heuristics` 用于排列 Profiler 批次和 EVT 编译顺序。没有估时的候选仍保留。检查 `probe` 的 `plan.forward`，模型对照可能依赖搜索范围之外的工具。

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

在独占 GPU 上执行。下面的策略示例将 CUTLASS 限于已安装的普通 Profiler 实例，保留 cuBLASLt 和 Triton。省略 `--policy` 会沿用[默认配置](configs/llama3.json)，其中还启用了融合 EVT 和调度扩展。使用不同搜索范围时请另建实验。

```bash
RUN="runs/${ID}_bf16"
PLAN='{"tools":{"cutlass":{"schedule_extensions":false,"build_supplement":false},"cublaslt":{},"triton":{}}}'
printf '%s\n' "$PLAN" | python3 -B -m l1_autotune run --precision BF16 --policy - --name "${ID}_bf16"
python3 -B -m l1_autotune verify "$RUN" --details
python3 -B -m l1_autotune lookup "$RUN/lookup.json"
python3 -B -m l1_autotune verify "$RUN" --execute
python3 -B -m l1_autotune verify "$RUN" --linear-core
```

- `--precision` 可选 BF16、INT8、INT4、FP8 或 NVFP4。默认负载为 B1、2048 个 Prefill token 和两个连续 Decode 步，共用 KV 缓存，Head 只计算末位。默认仅 NVFP4 合并 QKV 和 Gate/Up。[合并投影示例](configs/extended.json) 同时合并 FP8 投影。
- 矩阵从预打包输入计到完整 BF16 写回，包括必要的分块、归约和缩放。在线量化步骤独立测量。`workspace_mib` 为每次调用的额外空间上限，默认 `null` 使用设备容量作为合同上界。实际分配仍受可用显存限制。
- 模型对照分别采用 BF16 Linear、整数固定 EVT 或浮点低精度首个合法 Lt 推荐。低精度对照准备失败时，记录用于采集的 `decoded_mm`，该实现不进入矩阵部署表。
- 中断后用 `python3 -B -m l1_autotune resume "$RUN"` 继续原登记。保持代码、资产、工具、设备和策略不变。当前登记格式为 schema 8，旧实验使用相应源码快照。

## Agent 策略与搜索范围

`probe`、`inspect` 和 `run` 支持 `--config` 和 `--policy`。两者均接收 JSON 文件，其中一项可设为 `-` 从标准输入读取。工作负载、精度和验收规则由配置确定。策略只接受以下字段。

| 字段 | 用法 |
| --- | --- |
| `tools` | 指定时只启用列出的工具。未指定的选项继承原值。可用 `precisions`、`families`、`phases` 缩小范围，或在 `prefill`、`decode` 子对象里分别收窄参数。 |
| `budget` | 可调低累计发现预算 `search_s` 和单次调用上限 `tool_timeout_s`。模型加载、补编和框架验收另计。同进程的 Lt 调用无法用子进程超时机制中断。 |
| `reason` | 记录选择策略的依据。 |

CUTLASS 按精度分别配置 `bf16_split_k`、`integer_split_k`、`fp8_split_k`。Stream-K 使用 `stream_k_splits`。编译期 Swizzle、Profiler 报告的 Swizzle 和 Raster 分开记录。扩展构建的清单为 `l1_autotune_catalog.json`。运行参数回显不能证明实际调度发生变化。FP8 的常规累加与 FastAccum 由工作负载中的 `allow_fp8_fast_accum` 控制。

Triton 默认 `pruning=auto`，在确认上游性能模型的遥测或类型支持缺失时，记录原因并尝试 `early_only`。显式 `upstream` 禁止降级。P0 表示上游原生流程，P1 表示适配的模板或调优流程，P2 表示项目模板交由上游调优器实测。模型对照另记为 `baseline`。

## 如何判读结果

1. **覆盖范围。** 查看 `missing`、`coverage.groups` 和 `observations`。核对实际导出、短测、逐层验数、正式比较、重放和入表数量。零推荐、缺模板、超时及预算耗尽分别记录。已测组合只代表本次范围。
2. **数值与选型。** 同一物理问题可共享发现结果，矩阵按投影角色分别绑定。整数参考采用 INT64 点积，浮点采用 FP64 点积，矩阵默认抽查 512 个位置并检查全输出有限性。量化逐字节核对。候选逐层验数失败时按队列补位。默认最多 7 轮短测、21 轮交错比较、7 轮赢家重放。Prefill 使用基线预热，Decode 扫描两倍 L2 容量的缓冲区。
3. **性能含义。** `improved` 表示正式场优于对照。新进程仅重放赢家并用对照探针检查漂移，未重新比较全部候选。`baseline_faster` 表示入选工具实现慢于模型对照。`baseline_only` 和 `retained` 不计入调优收益。
4. **运行与部署。** 保留 `registration.json`、`results.jsonl`、`profiler/` 和 `artifacts/` 供离线复核。`verify --execute` 在原设备上逐项调用静态表，完整覆盖时再运行整次静态前向。`partial_table` 只覆盖已有条目。`--linear-core` 要求所有矩阵都有工具绑定，用两个新进程测矩阵区间，耗时不包含在线量化、Attention 等其他步骤。

推理使用 `lookup.json`、引用的产物和匹配的运行库。只加载可信二进制。[Table](runtime/__init__.py) 默认核对设备、运行时 ABI 和合同。矩阵绑定需要投影角色或完整调用名。缺项会报错，推理期间不触发调优。

```python
from l1_autotune.runtime import Table

table = Table("runs/<编号>/lookup.json")
run = table.bind(op, site)
output = run(*args)
```
