# Roofline 看板

[打开在线 Roofline 看板](https://ther-nullptr.github.io/roofline-dashboard/)

这个仓库用 GitHub Pages 自带的分支发布功能托管双语 Roofline 报告。所有电脑使用同一网址，默认数据取自 `backend/roofline.json`。

## 网站如何更新

1. 在仓库的 **Settings → Pages → Build and deployment** 中选择 **Deploy from a branch**，发布来源为 `main` 分支的 `/ (root)`。
2. 根目录的 `index.html` 由 Pages 内置的 Jekyll 读取 `frontend/index.html` 并指向仓库内的脚本、字体和默认 JSON。日常修改页面和实验数据后，合并进 `main` 就会触发新部署。
3. 可在 **Actions** 查看 **pages build and deployment**，部署成功后到 **Settings → Pages → Visit site** 打开。[GitHub Pages 发布说明](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)

## 两人协作

在个人仓库的 **Settings → Collaborators → Add people** 中输入合作者的 GitHub 用户名。对方接受邀请后即可克隆仓库、推送功能分支并向 `main` 提 Pull Request。[邀请合作者](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration/inviting-collaborators-to-a-personal-repository)

例如，合作者要新增一台设备，可以执行：

```bash
git switch main
git pull --ff-only
git switch -c data/add-device
# 编辑 backend/roofline.json，然后在本机预览
git add backend/roofline.json
git commit -m "Add device measurements"
git push -u origin data/add-device
```

在 GitHub 选择 **Compare & pull request**，请求另一人审阅。审阅时可用下方的本地预览命令检查界面和数据。合并到 main 后，GitHub Pages 自动更新正式网址。[GitHub Flow](https://docs.github.com/en/get-started/using-github/github-flow)

## 改什么文件

- 页面布局、字体和交互位于 `frontend/`，优化专栏文章位于 `blogs/`（通过 `blog.html` 展示）。
- 网站默认展示 `backend/roofline.json`。它可以是单设备报告，也可以是含 `devices` 数组的多设备报告。每个数组元素是完整的报告，带自己的 `hardware.id` 和 `hardware.name`、`ceilings` 和 `operators`。
- 在网页里导入 JSON 仅影响本次浏览。要让另一台电脑和其他访客看到新增数据，需把数据合并到仓库。
- 本地预览命令是 `python3 backend/server.py --port 8001`（主看板在 `/`、优化专栏在 `/blog.html`）。也可用 `mkdir -p dist` 和 `python3 backend/build_standalone.py --output dist/index.html --blog-output dist/blog.html` 生成离线单文件。生成目录已在 `.gitignore` 中排除。
- 若增量更新或新增博客文章，直接修改或新增纯 Markdown 文件到 `blogs/`（无需 YAML Front Matter，也无需改动 `blog.html` 或前端代码）。本地预览刷新即生效；推送到 `main` 后，GitHub Pages 会通过 `_config.yml` 与 `blog.html` 自动发现并加载所有 `blogs/*.md`（支持 `03b-`、`03.5-`、`09-` 等自然插入排序，并在文首通过 `> **所属原则**：...` 或 `> **分类**：无损优化` 自动归类）。

Thor 的 BF16 理论计算峰值按 NVFP4 理论峰值的四分之一推导，当前为 1035 ÷ 4 = 258.75 TFLOP/s。 [NVIDIA Thor 规格（稠密 FP4、FP8 及带宽）](https://developer.nvidia.com/blog/introducing-nvidia-jetson-thor-the-ultimate-platform-for-physical-ai/)

## Thor L1 自动调优 / Thor L1 autotuning

[静态查找表 / Static lookup](backend/thor_l1_lookup.json)

Jetson Thor T5000（sm_110a、20 SM）使用 WikiText-2 真实输入测量 Llama-3-8B 的 BF16、FP8 和 NVFP4。预打包 GEMM 从设备输入就绪计到 BF16 输出可用。Prefill 用热缓存，Decode 用冷缓存。用 Triton Autotuner、CUTLASS Profiler / EVT、cuBLASLt Heuristic 和 TVM TIRx 搜索模板支持的分块、流水线和调度配置，按硬件的 SM 数量、共享内存上限及工具合法性剪枝。

图上以选定配置的有效样本吞吐算术均值为纵坐标，Max 和 P50 时延使用同批样本。B1 Decode 的图上 P50 来自两步的合并样本，静态选核继续采用两步 P50 等权平均。方阵是独立校准。Linear Core 为模型内各 Linear Core CUDA Event 的累计实测，覆盖 Prefill 1 步或 Decode 32 步，调用内融合计入，独立 pack 和 producer 单列。

每格为 **Mean / Max TFLOP/s**。图点显示实际形状。QKV、GateUp 的计算合同与实现配置见静态查找表。NVFP4 Prefill-O 按指定的 cuBLASLt 实测（S#60291）展示，执行查找仍使用原冻结 `winner`。

| Operator | BF16 | FP8 | NVFP4 |
| --- | ---: | ---: | ---: |
| Square 4096³ | 191.61 / 193.88 | 418.38 / 427.32 | 649.82 / 661.27 |
| Square 8192³ | 162.09 / 165.26 | 342.71 / 374.84 | 563.57 / 628.29 |
| Prefill-Q | 196.38 / 211.83 | 374.70 / 378.92 | 347.06 / 356.84 |
| Prefill-O | 204.39 / 214.58 | 367.42 / 372.57 | 591.40 / 599.35 |
| Prefill-Gate | 176.99 / 216.89 | 309.91 / 343.54 | 374.70 / 390.17 |
| Prefill-Down | 106.17 / 108.19 | 317.84 / 327.06 | 673.60 / 683.41 |
| Decode-Q | 0.1859 / 0.2375 | 0.3476 / 0.4310 | 0.6389 / 0.6578 |
| Prefill Linear Core | 131.56 / 132.33 | 284.05 / 286.54 | 492.10 / 494.60 |
| Decode Linear Core | 0.2457 / 0.2459 | 0.4906 / 0.4909 | 0.8444 / 0.8449 |

### 查询与离线构建

查找表通过 `operator_table` 查询 `id` 或形状和缩放合同。读取 `winner.config` 和 `winner.binding` 定位执行配置，`source.batch` 和 `source.line` 定位公开来源索引。全表含 229 个有效选型（42 个真实 B1 投影、25 个 B64 合同、153 个扩展合同、9 个独立量化与打包）及两个保留的 NVFP4 B64 缺口。

```bash
python3 - <<'PYQ'
import json
with open("backend/thor_l1_lookup.json", encoding="utf-8") as stream:
    lookup = json.load(stream)
point = next(p for p in lookup["operator_table"] if p["id"] == "fp8/prefill/qkv/2048/default")
print(point["workload"]["contract"], point["winner"]["config"], point["winner"]["timing"]["median_ms"])
PYQ

mkdir -p dist
python3 backend/build_roofline_data.py --output dist/roofline.json
cmp backend/roofline.json dist/roofline.json
python3 backend/build_standalone.py --report dist/roofline.json --output dist/index.html
```

### 公共 JSON 格式

每个设备在 `operators` 中按精度提供点数组。常用字段为 `id`、`name`、`phase`、`shape`、适用时的 `m,n,k`、`ai`、`tflops`（Mean）、`max_tflops`、`p50_ms`、`samples`、`backend`、`parameters`、`source`。兼容旧字段 `max_throughput`、`sample_count`、`config`。缺失的 Max 一栏显示空值。精度、带宽和有据可查的理论峰值来自各设备报告，默认只绘制理论屋顶。浮点使用 TFLOP/s 与 FLOP/Byte，INT8、INT4 使用 TOPS 与 OP/Byte。

## AGX Orin L1 自动调优 / AGX Orin L1 autotuning

[静态查找表 / Static lookup](backend/agx_l1_lookup.json)

Jetson AGX Orin 64GB（sm_87、16 SM、JetPack 6.2.1、CUDA 12.6.68）用 WikiText-2 实际输入测量 Llama-3-8B。B1 Prefill 为 2048 token，Decode 为 M=1。候选按 SM 数量、共享内存、布局约束及 32 MiB 工作区剪枝。整数投影采用 row-col 缩放，时延计至 BF16 输出。整数方阵沿用独立校准的 INT32 输出合同。Linear Core 为实际 225 次调用的 CUDA Event 累计，Decode 每轮取实测两步的平均时延。

看板汇总已完成的多轮 L1 实验。以下数量按静态表中的 182 个矩阵合同统计，每个合同只计一次，包含不同批量和缩放方式。

| 搜索来源 | 合同数 | 查找表中的识别方式 |
| --- | ---: | --- |
| CUTLASS Profiler | 22 | `backend=cutlass_profiler`，搜索编译时已注册的实例 |
| CUTLASS 上游模板参数化搜索 | 106 | `backend=cutlass` 或 `cutlass_m1`。其中 7 项使用专用 GEMV，97 项使用 EVT 融合缩放与 BF16 写回，另有 2 项其他模板 |
| cuBLASLt | 46 | `config.source` 区分 Heuristic 推荐（11）与历史能力扩搜（35） |
| Triton | 8 | `backend=triton`，使用分块矩阵模板，搜索流程包含官方 `triton.autotune` |

Profiler 只遍历实例库中可用的实现。项目另行实例化 CUTLASS 上游模板，搜索 GEMV 的向量宽度和归约线程数，以及 EVT 的分块与流水线级数。两条路径均使用真实输入验数和计时。

NVIDIA 规格给出 204.8 GB/s 和稠密 INT8 GPU 峰值 85 TOPS。BF16 的 42.6 TFLOP/s 基于 16 SM、1.3 GHz 和与 FP16 同速的假设。INT4 的 170.4 TOPS 是假定每周期吞吐为 INT8 两倍的参考值。达成率用 Mean 除以对应算术强度处的理论上限。[NVIDIA Jetson Orin 规格](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/)

每格为 **Mean / Max**。BF16 单位为 TFLOP/s，INT8、INT4 单位为 TOPS。

| Operator | BF16 | INT8 | INT4 |
| --- | ---: | ---: | ---: |
| Square 4096³ | 30.08 / 33.50 | 52.44 / 62.65 | 117.55 / 121.44 |
| Square 8192³ | 33.30 / 33.37 | 57.91 / 63.05 | 98.01 / 113.90 |
| Prefill-Q | 36.16 / 38.32 | 61.22 / 63.35 | 116.18 / 123.86 |
| Prefill-O | 36.62 / 38.39 | 60.95 / 61.30 | 115.72 / 122.80 |
| Prefill-Gate | 27.25 / 32.73 | 62.49 / 64.20 | 125.55 / 125.82 |
| Prefill-Down | 26.68 / 31.25 | 67.25 / 67.49 | 120.15 / 126.58 |
| Decode-Q | 0.1600 / 0.1649 | 0.2824 / 0.2869 | 0.4536 / 0.4587 |
| Prefill Linear Core | 28.45 / 32.51 | 53.17 / 60.82 | 110.18 / 122.63 |
| Decode Linear Core | 0.1505 / 0.1653 | 0.2552 / 0.2696 | 0.4310 / 0.4616 |

查找表包含 182 个矩阵合同（含全部 48 个 B1 投影）和 6 个已实测的 Linear Core 组合。按 `operators` 中的 ID 或 `operator`、`phase`、`precision`、`shape`、`scale` 查询。读取 `config`、`workspace_bytes`、`execution` 定位原环境中的冻结实现，`measurement.source` 指向原实验计时行。

**BF16 Prefill 离线复核**（P50，单位 ms）

| 投影 | 冻结实现 | 收口正式 21 轮 | 独立回放 7 轮 | 历史同实现另一场正式 / 回放 |
| --- | --- | ---: | ---: | ---: |
| Gate | Triton 128×128×64，4 warps，2 stages | 10.4880 | 7.3851 | 7.3656 / 10.6310 |
| Down | cuBLASLt Algorithm 6，历史能力扩搜 | 8.1506 | 11.1997 | 7.7175 / 7.7169 |

两项均通过数值和实现身份核验。收口正式场的参考核时延漂移分别为 653.9% 和 87.4%，绝对时延跨场波动明显。看板的 Mean、Max 和 P50 均取自各自收口场的完整 21 轮，回放只用于复核。Gate 更早的 7.3354 ms 来自另一个 Triton 二进制，未计入同实现对照。

INT8 Square 4096³ 曾出现参考核 P50 从 9.73 升至 77.41 µs，目标核正式和独立回放 P50 为 2.2411、2.2436 ms。INT4 Prefill-Q 早期参考核从 9.31 升至 79.30 µs，本表采用收口配置的后续正式和独立回放，P50 为 0.5955、0.5876 ms。两项均通过验数，发布统计保留完整的 21 个正式样本。INT8 Decode K 采用收口确认的 cuBLASLt Algorithm 21。
