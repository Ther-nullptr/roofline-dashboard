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

NVIDIA Thor · Meta-Llama-3-8B · WikiText-2 · B1 · Prefill 2048 · Decode 连续两步 · 256 MiB 工作区

[看板数据](backend/roofline.json) 采用 Agent-guided Extended 的 Loose 诊断结果。Agent 根据本机工具回执选择 BF16、FP8 和 NVFP4，保留 Native 基础候选，对额外扩展空间剪枝。复用通过合同和环境核对的浮点候选，补齐缺失的官方配置。候选池冻结后，程序统一短测、验数、决赛并回放。

每格为 **P50 时延换算的吞吐（对应 Roofline 达成率）**。每个点的屋顶取精度峰值和带宽乘算术强度中的较小值。带宽为 273 GB/s，算术强度按实际输入、权重、输出的逻辑字节计算。BF16 写回 BF16，FP8 和 NVFP4 写回 FP32。

| 位置 | BF16 · TFLOP/s | FP8 · TFLOP/s | NVFP4 · TFLOP/s |
|---|---|---|---|
| Square 4096³ | 141.44（54.7%） | 246.75（66.2%） | 301.95（69.2%） |
| Square 8192³ | 107.41（41.5%） | 193.64（37.5%） | 410.98（47.1%） |
| Prefill-Q | 162.95（63.0%） | 300.92（94.2%） | 356.84（90.7%） |
| Prefill-O | 162.10（62.6%） | 300.92（94.2%） | 356.84（90.7%） |
| Prefill-Gate | 178.90（69.1%） | 312.74（87.9%） | 368.79（87.2%） |
| Prefill-Down | 121.27（46.9%） | 260.98（50.5%） | 500.80（63.4%） |
| Decode-Q | 0.2520（92.4%） | 0.4499（82.5%） | 0.6429（66.6%） |
| Prefill Linear Core | 152.97（59.1%） | 282.22（77.1%） | 384.14（83.3%） |
| Decode Linear Core | 0.2449（89.7%） | 0.4648（85.2%） | 0.6653（68.8%） |

- 方阵是预打包裸 GEMM，取 21 轮决赛时延中位数。
- Q、O、Gate、Down 是独立投影，取 7 轮模型回放中相应调用的时延中位数。Decode-Q 合并两步样本。
- Linear Core 每步累计 225 次裸 GEMM。Decode 在每轮内先平均两步时延，再取各轮中位数。外部打包、缩放和转换单列。

### 查询与离线构建

```bash
python3 - <<'PYQ'
import json
with open("backend/roofline.json", encoding="utf-8") as stream:
    thor = next(d for d in json.load(stream)["devices"] if d["hardware"]["id"] == "nvidia-thor")
point = next(p for p in thor["operators"]["FP8"] if p["name"] == "Prefill-Q")
print(point["shape"], point["backend"], point["parameters"], point["p50_ms"])
PYQ

mkdir -p dist
python3 backend/build_roofline_data.py --output dist/roofline.json
cmp backend/roofline.json dist/roofline.json
python3 backend/build_standalone.py --report dist/roofline.json --output dist/index.html
```

[历史静态查找表](backend/thor_l1_lookup.json) 保留此前的合并投影、其他批量与量化选型。该表按平均吞吐展示，QKV 和 GateUp 等合同与当前独立投影有差异。需要复查旧图时，显式传入 `--base-report backend/roofline.json --l1-lookup backend/thor_l1_lookup.json`。

### 公共 JSON 格式

每个设备在 `operators` 中按精度提供点数组。`tflops` 是图上读数，`statistic` 为 `final_p50` 或 `replay_p50` 时分别来自决赛或回放，其他设备沿用其报告口径。`mean_tflops`、`max_tflops`、`p50_ms` 和 `samples` 描述同批样本。`backend` 和 `parameters` 记录选核及公开参数。浮点用 TFLOP/s 与 FLOP/Byte，整数用 TOPS 与 OP/Byte。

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
