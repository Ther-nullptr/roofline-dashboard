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

公开的 [Thor L1 静态查找表](backend/thor_l1_lookup.json) 包含 85 个算子合同、83 个可重放选型。图上按 74 个 GEMM/GEMV 选型的逐样本 Mean TFLOP/s 绘制（BF16 27、FP8 22、NVFP4 25）。可按阶段、M、投影及缩放合同筛选。 [完整逐算子结果与实验设置](https://github.com/Ther-nullptr/roofline-dashboard/pull/2)

The chart keeps the existing square calibrations, measured and theoretical ceilings, and in-model Linear Core measurements. Historical in-model projections, fused measurements, multi-launch measurements and composite estimates retain their own categories. The L1 arithmetic-intensity coordinate estimates one logical read of the packed inputs and one BF16 output write, including FP8 scales and NVFP4 K16 block scales. It excludes NVFP4 global/segment metadata, storage padding and physical cache/DRAM traffic. Standalone scale, quantization and packing remain in the lookup.

按 `operator_table[].id` 查询实际形状和缩放合同。`winner` 给出选中实现、原生参数、毫秒延迟以及 Mean / P50 / Max TFLOP/s。选中的测量批次由 `selected_measurement` 指向，`measurements` 分别保留各批次、各频率档的后端 P50。持平点保留选中配置和同轮持平候选。`winner: null` 表示原合同的证据有缺口。独立量化保留毫秒延迟。公开来源为实验编号及行号。

查询 FP8 per-tensor Prefill O（2048×4096×4096），再从公开查找表重建看板数据。

```bash
python3 -c 'import json; rows = json.load(open("backend/thor_l1_lookup.json"))["operator_table"]; row = next(r for r in rows if r["id"] == "fp8/prefill/o/2048/constructed_tensor"); print(row["winner"]["backend"], row["winner"]["timing"]["median_ms"], row["winner"]["parameters"])'
python3 backend/build_roofline_data.py --base-report backend/roofline.json \
  --l1-lookup backend/thor_l1_lookup.json --output /tmp/thor-roofline.json
```
