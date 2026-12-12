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

Thor 的 BF16 理论计算峰值按 NVFP4 理论峰值的四分之一推导，当前为 1035 ÷ 4 = 258.75 TFLOP/s。

## Thor L1 选型 / Thor L1 selections

[下载或查看静态查找表](backend/thor_l1_lookup.json) · [逐算子配置与实验设置](https://github.com/Ther-nullptr/roofline-dashboard/pull/2)

在 Jetson Thor T5000 上，用 WikiText-2 驱动 Llama-3-8B，记录 B1、B64 的 Prefill 和 Decode，并补测不同缩放与布局。85 项中有 83 项选定实现，均通过原实验环境的独立进程重放。公开表记录配置和统计，重建图表无需模型、GPU 或原实验文件。

| 类别 | 有选型 / 登记数 | 看板显示 |
| --- | ---: | --- |
| BF16 | 27 / 27 | 27 个 L1 点 |
| FP8 | 22 / 22 | 22 个 L1 点，逐 token × 输出通道与逐张量缩放分列 |
| NVFP4 | 25 / 27 | 25 个 L1 点，缺少原缩放证据的两项保留 `winner: null` |
| 独立量化、求 scale 和打包 | 9 / 9 | 在查找表中报告毫秒延迟 |

### 如何读表

- 按 `operator_table[].id` 定位。相同 M×N×K 可能有不同输入步长、缩放合同或采集版本，请同时核对 `workload` 中的布局和 `variant`。例如 BF16 Head 的 M=2 有连续和跨步两种激活布局。
- `winner` 是选中实现。`config` 保留原生参数，`parameters` 是便于展示的摘要。cuBLASLt 的 tile、stages 和 cluster 表示库枚举 ID。原实验重放通过不代表其他软件版本或设备上的排名也相同。
- `selected_measurement` 用 `batch` 和 `line` 对应到 `measurements[].source`。S 为原始测量，J 为联合复测，A 为 12 项分档复测。编号如 `A#1568` 可用于对照 PR 表格。各批次和频率档独立统计。
- `selection_outcome` 区分跨后端持平、同后端持平及对照不稳。后端选中数包含持平项。`best_by_backend` 列出该组各后端最低 P50，`stable: false` 表示未过稳定性门槛，`stable: null` 表示当时未设此门槛。未过门槛的配对候选单列于 `excluded_unstable`。参考漂移另见 `reference_warning`。
- 图中 74 个 L1 点采用同一选中配置的逐样本吞吐均值。只计预打包 GEMM/GEMV 至 BF16 写回，独立量化及打包另计。历史模型内测量、融合算子、组合估算、方阵校准和整模 Linear Core 各自保留原口径。

The 74 L1 points show mean throughput for the selected kernels. The lookup also lists nine standalone quantization and packing measurements and two unresolved NVFP4 contracts. Arithmetic intensity estimates one logical read of each packed input and one BF16 output write, including FP8 scales and NVFP4 K16 block scales. It excludes NVFP4 global and segment metadata, storage padding and physical cache or DRAM traffic.

### 查询和重建

从仓库根目录查询 FP8 逐张量 Prefill O（2048×4096×4096）。该项采用 TIRx 的 Thor 适配实现，P50 约 0.20131 ms。

```bash
python3 - <<'PY'
import json
from pathlib import Path

rows = json.loads(Path("backend/thor_l1_lookup.json").read_text(encoding="utf-8"))["operator_table"]
row = next(r for r in rows if r["id"] == "fp8/prefill/o/2048/constructed_tensor")
winner = row["winner"]
print(winner["implementation"], winner["timing"]["median_ms"], winner["parameters"])
PY
```

使用 Python 3.9+ 即可将查找表中的 L1 点与现有报告中的屋顶、历史点合成一份报告。下列命令将其写入忽略提交的 `dist/`，并与默认数据逐字节核对。

```bash
mkdir -p dist
python3 backend/build_roofline_data.py --output dist/roofline.json
cmp backend/roofline.json dist/roofline.json
```
