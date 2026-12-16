# l1_autotune 使用说明

从仓库根目录运行 `python3 -B -m l1_autotune`。命令行和 Agent 共用同一入口，标准输出为 JSON，进度写入标准错误。默认配置见 [llama3.json](configs/llama3.json)。

## 准备环境

以下命令只需要 Python 标准库。没有 GPU 时，`probe` 仍可列出请求范围和缺失的依赖。

```bash
python3 -B -m unittest discover -s l1_autotune/tests
python3 -B -m l1_autotune --help
python3 -B -m l1_autotune probe --precision BF16
```

实机运行需要 Linux、CUDA 版 PyTorch、CUDA Toolkit、C++17 编译器以及 Transformers、Accelerate、Safetensors、PyArrow 和 NumPy。准备本地 Meta-Llama-3-8B 模型目录（含 safetensors 权重、配置和分词器）及带 `text` 列的 WikiText-2 test Parquet。

在仓库根目录设置环境变量，把尖括号内的内容替换为本机值。进入独立的工作目录后再运行调优命令，避免把模型路径、设备标识和本机二进制提交到仓库。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES='<目标 GPU>'
export CUDA_HOME='<CUDA Toolkit 目录>'
export PATH="$CUDA_HOME/bin:$PATH"
export L1_MODEL='<模型目录的绝对路径>'
export L1_WIKITEXT='<Parquet 文件的绝对路径>'
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export L1_WORK='<仓库外工作目录的绝对路径>'
mkdir -p "$L1_WORK" && cd "$L1_WORK"
```

| 后端 | 运行前检查 |
| --- | --- |
| CUTLASS Profiler | 将 `L1_CUTLASS` 指向源码树，`L1_PROFILER` 指向 `cutlass_profiler`，`L1_CUTLASS_LIBRARY` 指向同一次构建的 `libcutlass.so`。使用绝对路径，将库目录加入 `LD_LIBRARY_PATH`。 |
| cuBLASLt | 确认 CUDA 头文件、`libcublasLt` 和兼容的运行库可用。检查 `probe` 报告的版本。 |
| Triton | 安装与 PyTorch 兼容的 Triton。矩阵调优还需要 [triton-lang/kernels 的固定版本](https://github.com/triton-lang/kernels/tree/e16236ab73f0d4334d0752f9ee4fbc6b263431a6)。将含 `kernels/` 的仓库根目录加入 `PYTHONPATH`，检查 `tools.triton.gemm`。 |

先看 `probe` 的 `plan.forward`。即使未选择某个搜索工具，原模型前向仍可能依赖该工具。BF16 使用 PyTorch Linear。INT8 和 INT4 的基线需要 CUTLASS 头文件、NVCC 和相应整数指令。FP8 和 NVFP4 的基线要求 cuBLASLt 对实际矩阵返回可用推荐。

## 采集、调优和重放

先用 `inspect` 运行模型，核对真实调用的形状、布局、缩放、工作区和工具适用性。确认范围后在独占 GPU 上执行 `run`。每次 `inspect` 和 `run` 使用新编号。

```bash
ID="$(date -u +%Y%m%dT%H%M%SZ)"
RUN="runs/$ID"
python3 -B -m l1_autotune probe --precision BF16
python3 -B -m l1_autotune inspect --precision BF16 --name "${ID}_inspect"
python3 -B -m l1_autotune run --precision BF16 --name "$ID"
python3 -B -m l1_autotune verify "$RUN" --details
python3 -B -m l1_autotune lookup "$RUN/lookup.json"
python3 -B -m l1_autotune verify "$RUN" --execute
```

`--precision` 可选 BF16、INT8、INT4、FP8 或 NVFP4。省略时使用配置中的全部精度。保持各阶段的精度、配置和策略一致。中断后用 `python3 -B -m l1_autotune resume "$RUN"` 继续。运行期间保持权重和语料不变。代码、环境、数据或策略变化时另起一次运行。

## Agent 调用

`probe`、`inspect` 和 `run` 支持 `--config` 和 `--policy`。两者均接收 JSON 文件，也可将其中一项设为 `-` 从标准输入读取。把工作负载、精度和验收规则写入配置。策略只接收以下字段。

| 策略字段 | 用法 |
| --- | --- |
| `tools` | 省略时沿用配置，指定时只启用列出的工具。为所选工具提供本次选项，用 `precisions` 和 `families` 收窄范围。 |
| `budget` | 可调低累计搜索预算 `search_s` 和单次工具调用上限 `tool_timeout_s`，单位为秒。 |
| `reason` | 记录选择策略的依据。 |

CUTLASS 支持 `integer_split_k`、`fp8_split_k` 和 `split_k_policy`。选择 `underfilled` 时，显式提供包含单分片的分片列表。cuBLASLt 用 `recommendations` 指定推荐数上限或 `auto`。Triton 默认使用 `pruning=upstream`。性能模型所需的遥测不可用时，可显式选择 `early_only`，保留上游资源剪枝并由 Triton 实测。

## 检查结果

- `registration.json` 保存配置和环境，`results.jsonl` 追加采集、发现、验数、计时与重放记录。保留对应的 `artifacts/` 和 `profiler/` 目录，以便用 `verify --details` 离线复核。
- 检查 `missing`、`coverage` 和 `decisions`。工具缺失、零推荐和执行失败分别记录。仅有基线时，`baseline_only` 不能计为调优收益。即使退出码为零，也要检查实际入表范围。
- `lookup.json` 供 [Table.bind 和 Table.dispatch](runtime/__init__.py) 使用。只加载可信来源的本机二进制。`verify --execute` 在登记的 GPU 上用真实输入执行表中实现。`partial_table` 表示只验证了已有条目。覆盖完整的精度还会执行整次静态前向。
