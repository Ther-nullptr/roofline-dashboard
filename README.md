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

Jetson Thor T5000 使用 WikiText-2 真实输入测量 Llama-3-8B 的 BF16、FP8 和 NVFP4。图点使用 [Agent-guided Extended 的选核结果](backend/roofline.json)，静态查找表保留此前的合并投影与其他批量选型。Prefill 为 2048 个 token，Decode 连续两步，工作区为 256 MiB。

图上以选定配置的有效样本吞吐算术均值为纵坐标，Max 和 P50 时延使用同批样本。B1 Decode-Q 的 P50 来自两步的合并样本。方阵是独立校准。Linear Core 每步累计 225 次裸 GEMM，Decode 每轮取两步的平均时延。独立打包、缩放和转换单列。

每格为 **Mean / Max TFLOP/s**。图点显示实际形状。

| Operator | BF16 | FP8 | NVFP4 |
| --- | ---: | ---: | ---: |
| Square 4096³ | 136.38 / 189.84 | 244.48 / 271.75 | 305.27 / 332.17 |
| Square 8192³ | 106.64 / 132.83 | 203.42 / 251.25 | 410.62 / 424.40 |
| Prefill-Q | 162.57 / 170.19 | 297.80 / 319.42 | 352.41 / 377.88 |
| Prefill-O | 161.58 / 169.47 | 297.53 / 315.02 | 351.91 / 374.84 |
| Prefill-Gate | 180.16 / 219.51 | 306.41 / 318.83 | 367.06 / 381.69 |
| Prefill-Down | 121.14 / 124.35 | 259.95 / 275.68 | 498.62 / 519.33 |
| Decode-Q | 0.2482 / 0.2562 | 0.4552 / 0.4977 | 0.6365 / 0.7000 |
| Prefill Linear Core | 152.75 / 155.12 | 282.11 / 283.04 | 384.38 / 385.60 |
| Decode Linear Core | 0.2446 / 0.2452 | 0.4638 / 0.4663 | 0.6646 / 0.6662 |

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

复查旧图时，显式传入 `--base-report backend/roofline.json --l1-lookup backend/thor_l1_lookup.json`。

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
