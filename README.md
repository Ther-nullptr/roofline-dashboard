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

查找表通过 `operator_table` 查询 `id` 或形状和缩放合同。读取 `winner.config` 和 `winner.binding` 定位执行配置，`source.batch` 和 `source.line` 标识批次和记录行号。全表含 229 个有效选型（42 个真实 B1 投影、25 个 B64 合同、153 个扩展合同、9 个独立量化与打包）及两个保留的 NVFP4 B64 缺口。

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

## 公共 JSON 格式

查找表中的批次和编译产物用公开代号关联。同一代号对应同一来源，可用来核对选核与计时。设备回放需使用原实验归档中的环境、静态表和编译产物。

每个设备在 `operators` 中按精度提供点数组。常用字段为 `id`、`name`、`phase`、`shape`、适用时的 `m,n,k`、`ai`、`tflops`、`max_tflops`、`p50_ms`、`samples`、`backend`、`parameters`、`source`。图上纵坐标取 `tflops`。Thor 和 AGX Orin 使用平均吞吐，Ada 使用 P50 时延换算的吞吐，并用 `statistic` 标明时延来源。

兼容旧字段 `max_throughput`、`sample_count`、`config`。缺失的 Max 一栏显示空值。精度、带宽和有据可查的理论峰值来自各设备报告，默认只绘制理论屋顶。浮点使用 TFLOP/s 与 FLOP/Byte，INT8、INT4 使用 TOPS 与 OP/Byte。

## RTX 6000 Ada · Agent-guided Extended

[L1 自动调优](https://github.com/Ther-nullptr/roofline-dashboard/pull/6) · [测量流程、选核试错与 36 点复算代码（Markdown）](https://raw.githubusercontent.com/Ther-nullptr/roofline-dashboard/refs/pull/6/head/l1_autotune/docs/ada-agent-guided.md)

Ada 的 36 个点来自同一轮 Loose 选型。Meta-Llama-3-8B 在 WikiText-2 上以 B1 运行，Prefill 2048 个 token，沿用 KV 缓存连续 Decode 两步。工作区为 256 MiB。

每种精度有 9 个点。两个方阵取 21 轮独立决赛时延的中位数。其余 7 点来自冻结选型后的 7 轮模型回放。Prefill 取 Q、O、Gate、Down 各 224 个区间，Decode 取 Q 的 448 个区间。两个 Linear Core 分别累计每步 225 次裸 GEMM 的时间，Decode 在同一轮内先对两步取平均。投影点和汇总点共用样本。

Ada 的 `tflops` 为运算量除以 P50 时延，`statistic` 区分 `final_p50` 和 `replay_p50`。同批样本的逐次吞吐均值与最大值分别为 `mean_tflops`、`max_tflops`。输入已打包，BF16、FP8、INT8 / INT4 分别写出 BF16、FP32、INT32。外部量化、缩放及转换另计。算术强度取 `ops / operand_bytes`，参考上限为 915 / 2505 折算的稠密峰值和 960 GB/s 乘以算术强度中的较小值。INT4 算力上限为推导值。此轮保留诊断选型，未发布部署表。

## AGX Orin L1 实测吞吐与选核

Jetson AGX Orin 64GB · Llama-3-8B · WikiText-2 · B1 · Prefill 2048 tokens · Decode M=1

每项列出历次自动调优中**平均吞吐最高的实现**和对应选核。对通过验数的配置，逐次计算 21 轮正式吞吐并取算术平均。整数投影含行列缩放和 BF16 写回，整数方阵输出 INT32。Linear Core 使用 225 次调用的完整组合实测值。

| 算子 | BF16 (TFLOP/s) | INT8 (TOPS) | INT4 (TOPS) |
| --- | --- | --- | --- |
| Square 4096³ | **30.08**<br>CUTLASS Profiler · 256×128×64, 3 stages | **54.12**<br>CUTLASS GEMM · 128×128×64, 3 stages | **117.55**<br>CUTLASS Profiler · 128×128×128, 5 stages |
| Square 8192³ | **33.30**<br>cuBLASLt · Algo 6, Tile 24, Swizzle 1 | **57.91**<br>CUTLASS Profiler · 256×128×64, 3 stages | **98.01**<br>CUTLASS GEMM · 128×128×128, 3 stages |
| Prefill Q | **37.62**<br>cuBLASLt · Algo 6, Tile 24, Swizzle 1 | **62.62**<br>CUTLASS EVT · 128×128×64, 4 stages | **116.57**<br>CUTLASS EVT · 128×128×128, 4 stages |
| Prefill K | **35.06**<br>cuBLASLt · Algo 6, Tile 23, Swizzle 1 | **54.04**<br>CUTLASS EVT · 128×128×64, 4 stages | **89.93**<br>CUTLASS EVT · 128×128×128, 4 stages |
| Prefill V | **34.66**<br>cuBLASLt · Algo 6, Tile 23, Swizzle 1 | **55.19**<br>CUTLASS EVT · 128×128×64, 4 stages | **91.80**<br>CUTLASS EVT · 128×128×128, 3 stages |
| Prefill O | **37.77**<br>cuBLASLt · Algo 6, Tile 24, Swizzle 1 | **61.67**<br>CUTLASS EVT · 128×128×64, 4 stages | **117.51**<br>CUTLASS EVT · 128×128×128, 4 stages |
| Prefill Gate | **32.74**<br>cuBLASLt · Algo 6, Tile 23, Swizzle 1 | **64.01**<br>CUTLASS EVT · 128×128×64, 3 stages | **125.55**<br>CUTLASS EVT · 128×128×128, 4 stages |
| Prefill Up | **33.14**<br>cuBLASLt · Algo 6, Tile 24, Swizzle 1 | **61.68**<br>CUTLASS EVT · 128×128×64, 3 stages | **125.44**<br>CUTLASS EVT · 128×128×128, 4 stages |
| Prefill Down | **31.16**<br>cuBLASLt · Algo 6, Tile 23, Swizzle 0 | **68.32**<br>cuBLASLt · Algo 21, Tile 23, Swizzle 0 | **124.11**<br>CUTLASS EVT · 128×128×128, 3 stages |
| Prefill Head | **0.1790**<br>CUTLASS Profiler · 64×64×64, 5 stages | **0.3558**<br>CUTLASS GEMV · 8 lanes, vec 8 | **0.6992**<br>CUTLASS EVT · 32×64×128, 3 stages |
| Prefill Linear Core | **28.45**<br>Triton + cuBLASLt | **54.44**<br>CUTLASS EVT + cuBLASLt | **110.18**<br>CUTLASS EVT |
| Decode Q | **0.1610**<br>CUTLASS GEMV · 8 lanes, vec 8 | **0.2824**<br>CUTLASS GEMV · 32 lanes, vec 16 | **0.4536**<br>CUTLASS EVT · 32×64×128, 3 stages |
| Decode K | **0.1244**<br>CUTLASS GEMV · 32 lanes, vec 8 | **0.1826**<br>CUTLASS GEMV · 16 lanes, vec 16 | **0.2500**<br>CUTLASS EVT · 32×64×128, 4 stages |
| Decode V | **0.1239**<br>CUTLASS GEMV · 32 lanes, vec 8 | **0.1733**<br>CUTLASS GEMV · 32 lanes, vec 16 | **0.2482**<br>CUTLASS EVT · 32×64×128, 4 stages |
| Decode O | **0.1600**<br>CUTLASS GEMV · 32 lanes, vec 8 | **0.2834**<br>CUTLASS GEMV · 32 lanes, vec 16 | **0.4539**<br>CUTLASS EVT · 32×64×128, 3 stages |
| Decode Gate | **0.1752**<br>Triton Persistent · 16×128×64, 2 stages | **0.3343**<br>CUTLASS GEMV · 8 lanes, vec 16 | **0.6217**<br>CUTLASS EVT · 32×128×128, 4 stages |
| Decode Up | **0.1750**<br>Triton Persistent · 16×128×64, 2 stages | **0.3332**<br>CUTLASS GEMV · 32 lanes, vec 16 | **0.6218**<br>CUTLASS EVT · 32×128×128, 4 stages |
| Decode Down | **0.1734**<br>Triton · 32×128×64, 3 stages | **0.3302**<br>CUTLASS EVT · 32×64×64, 4 stages | **0.6110**<br>CUTLASS EVT · 32×64×128, 4 stages |
| Decode Head | **0.1798**<br>Triton · 16×16×32, 5 stages | **0.3563**<br>Triton · 32×32×64, 3 stages | **0.7107**<br>CUTLASS EVT · 32×64×128, 3 stages |
| Decode Linear Core | **0.1505**<br>CUTLASS GEMV + torch.mm | **0.2645**<br>CUTLASS EVT + CUTLASS GEMV | **0.4310**<br>CUTLASS EVT |

CUTLASS Profiler 对应注册实例，GEMM、GEMV 和 EVT 对应单独参数化搜索的上游模板。查看[完整选核表](backend/agx_l1_lookup.json)中的 `backend`、`kernel` 和 `config` 可定位每个算子的具体实现，Linear Core 的逐项选核在 `members` 中。
