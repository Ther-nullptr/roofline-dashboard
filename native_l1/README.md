# native_l1 使用说明

用 `python3 -B -m native_l1` 启动。命令行和 Agent 共用同一入口，标准输出为 JSON，进度写入标准错误。当前模型适配器使用 Meta-Llama-3-8B 和 WikiText-2。

## 离线检查

在仓库根目录执行。单元测试只依赖 Python 标准库。没有 CUDA 时，`probe` 仍会列出请求范围和缺少的依赖。

```bash
python3 -B -m unittest discover -s native_l1/tests
python3 -B -m native_l1 --help
python3 -B -m native_l1 probe --config native_l1/configs/smoke.json
```

## 准备 GPU 环境

使用 Linux、CUDA 版 PyTorch、CUDA Toolkit、C++17 编译器，以及兼容的 Transformers、Accelerate、Safetensors、PyArrow 和 NumPy。准备好本地模型目录，包含 safetensors 权重、模型配置和分词器。语料使用带 `text` 列的 WikiText-2 test Parquet。

在同一个 shell 中设置以下变量。把尖括号中的内容替换为本机值。将运行目录放在仓库之外，避免把模型路径、设备标识和本机二进制随代码提交。

```bash
export L1_ROOT="$PWD"
export PYTHONPATH="$L1_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES='<目标 GPU>'
export CUDA_HOME='<CUDA Toolkit 目录>'
export PATH="$CUDA_HOME/bin:$PATH"
export QAGENT_MODEL='<模型目录的绝对路径>'
export QAGENT_WIKITEXT='<Parquet 文件的绝对路径>'
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export L1_WORK='<独立运行目录的绝对路径>'
mkdir -p "$L1_WORK" && cd "$L1_WORK"
```

按使用的后端准备依赖。

| 后端 | 运行前检查 |
| --- | --- |
| CUTLASS Profiler | `QAGENT_CUTLASS` 指向源码树，`QAGENT_PROFILER` 指向 `cutlass_profiler`，`QAGENT_CUTLASS_LIBRARY` 指向同一次构建的 `libcutlass.so`。使用绝对路径，将库目录加入 `LD_LIBRARY_PATH`，确保配套依赖可见。 |
| cuBLASLt | 需要可编译的 CUDA 头文件、可链接的 `libcublasLt` 和兼容的运行库。检查 `probe` 报告的版本。 |
| Triton | 安装与 PyTorch 兼容的 Triton。矩阵调优还需要 [triton-lang/kernels 的固定版本](https://github.com/triton-lang/kernels/tree/e16236ab73f0d4334d0752f9ee4fbc6b263431a6)。把含 `kernels/` 的仓库根目录加入 `PYTHONPATH`，确认 `tools.triton.gemm` 为 `triton-lang/kernels`。 |

从 `probe` 的 `plan.forward` 检查原模型前向依赖。BF16 使用 PyTorch Linear。INT8 和 INT4 的原模型对照需要 CUTLASS 头文件、NVCC 和目标整数指令。FP8 和 NVFP4 的前向需要 cuBLASLt 为实际矩阵返回可用推荐。即使策略排除了相应调优工具，前向仍需这些依赖。

## 采集与调优

[smoke.json](configs/smoke.json) 限定每阶段每类算子的采集范围，默认 BF16。第一次运行先检查环境和真实调用，再做独立进程功能验证。每次 `inspect` 和 `run` 使用新编号。

```bash
CFG="$L1_ROOT/native_l1/configs/smoke.json"
ID="$(date -u +%Y%m%dT%H%M%SZ)"
python3 -B -m native_l1 probe --config "$CFG"
python3 -B -m native_l1 inspect --config "$CFG" --name "${ID}_inspect"
python3 -B -m native_l1 run --config "$CFG" --functional --name "${ID}_check"
```

- `probe` 读取设备资源、工具和前向依赖。`inspect` 运行模型，列出实际调用的精度、阶段、形状、布局、缩放、工作区及工具适用性。
- `run --functional` 调用工具，在新进程中重新采集输入并验数。检查 `validated`、`sources` 和 `failures`。该模式不生成查找表。
- 用 `--precision` 指定 BF16、INT8、INT4、FP8 或 NVFP4。保留同一范围时，给各阶段传入相同的配置、精度和策略。

在独占 GPU 上运行正式比较。以下命令沿用前面的范围。需要完整范围时，改用 [llama3.json](configs/llama3.json) 并重新核对设备和预算。

```bash
RUN="runs/${ID}_table"
python3 -B -m native_l1 run --config "$CFG" --name "${ID}_table"
python3 -B -m native_l1 verify "$RUN" --details
python3 -B -m native_l1 lookup "$RUN/lookup.json"
python3 -B -m native_l1 verify "$RUN" --execute
```

## Agent 策略与结果

`probe`、`inspect` 和 `run` 均可接收 `--policy`。配置和策略支持 JSON 文件，或用 `-` 从标准输入读取其中一项。策略只接受下列字段。

| 字段 | 用法 |
| --- | --- |
| `tools` | 选择已配置的 `cutlass`、`cublaslt`、`triton`。各工具可用 `precisions`、`families` 收窄范围。省略整个字段沿用配置，显式指定时只调用列出的工具。 |
| `budget` | 可调低原配置的累计发现预算 `search_s` 和单次工具调用上限 `tool_timeout_s`，单位为秒。 |
| `reason` | 记录本次策略依据。 |

CUTLASS 可指定 `integer_split_k`、`fp8_split_k` 和 `split_k_policy`。选择 `underfilled` 时，分片列表须包含单分片。cuBLASLt 用 `recommendations` 指定推荐数上限或 `auto`。Triton 默认使用 `pruning=upstream`。目标环境缺少性能模型所需的遥测时，可以显式选择 `early_only`，保留上游资源剪枝并交给原生调优器实测。

运行目录中的 `registration.json` 保存配置和环境，`results.jsonl` 保存采集、发现、验数、计时与重放记录。`verify --details` 可离线复核。检查 `coverage` 中的实际调用、重放和入表数量，以及 `decisions` 中的裁决。仅有基线时，`baseline_only` 不能计为调优收益。

`lookup.json` 供 [Table.bind](runtime/__init__.py) 和 `Table.dispatch` 使用。保留相应的 `artifacts/`、`profiler/` 及登记时的运行环境。只加载可信来源的本机二进制。`verify --execute` 在原 GPU 上用真实输入逐项调用静态表。看到 `partial_table` 时，仅验证了已有条目。覆盖完整的精度还会执行整次静态前向。

中断后用 `python3 -B -m native_l1 resume "$RUN"` 接续未完成的阶段。代码、设备、工具、配置或模型发生变化时使用新编号。执行期间保持权重与语料不变。
