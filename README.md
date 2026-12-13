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

[静态查找表 / Static lookup](backend/thor_l1_lookup.json) · [PR #2](https://github.com/Ther-nullptr/roofline-dashboard/pull/2)

Jetson Thor T5000（sm_110a，20 SM）运行 Llama-3-8B，使用 WikiText-2 留出窗口的真实输入。B1 和 B64 分别记录 Prefill 和 Decode 的物理形状。GEMM 采用预打包输入至完整 BF16 写回的 CUDA Event 延迟。Decode 使用冷缓存，Prefill 使用热缓存。时钟条件随选中记录保留。理论屋顶为 BF16 258.75、FP8 517、NVFP4 1035 TFLOP/s，带宽 273 GB/s。

使用 CUTLASS Profiler、官方 EVT 和原生块缩放模板、cuBLASLt Heuristic、Triton Autotuner 与上游模板、TVM TIRx。按实际 SMEM、寄存器、工作区和 API 合法性剪枝。以正确性通过且完整正式计时的最低 P50 选核。B1 Decode 取同一配置在两步真实输入上的 P50 等权平均。方阵来自原校准。Linear Core 单独取整模已有的完整组合实测。

42 个真实 B1 投影，25 个有结果的 B64 合同，153 个扩展合同，以及 9 个独立量化和打包项。NVFP4 B64 Prefill 的 Down 逐请求缩放与 QKV 逐请求分段缩放保留 `winner: null`。

默认每种精度显示 9 个点。通过查看范围切换到 B1、B64、扩展合同或诊断。FP8 逐张量缩放与逐 token × 输出通道缩放各有独立条目。图中吞吐为逐样本 2MNK 除以延迟后取平均，横坐标按逻辑流量计入 FP8 scales、NVFP4 K16 块 scales 和 BF16 输出。整模 Core 的算术强度使用模型逻辑流量估算。

The dashboard defaults to nine points per precision. Use **View** for all B1 projections, B64, extensions or diagnostics. The lookup contains one executable configuration per contract, with its CUDA timing, native parameters and original evidence reference.

### 默认点 / Default points

单元格为 Mean / Max TFLOP/s · P50 ms · 后端。三种精度的核心配置及形状可在看板详情中查看。

| 算子 Points | BF16 | FP8 | NVFP4 |
| --- | --- | --- | --- |
| Square 4096³ | 191.61 / 193.88 · 0.71402 · CUTLASS | 418.38 / 427.32 · 0.32592 · CUTLASS | 649.82 / 661.27 · 0.21014 · cuBLASLt |
| Square 8192³ | 162.09 / 165.26 · 6.77101 · CUTLASS | 342.71 / 374.84 · 3.18877 · CUTLASS | 563.57 / 628.29 · 1.95482 · CUTLASS |
| Prefill Q / QKV | 196.38 / 211.83 · 0.32749 · TVM TIRx | 374.70 / 378.92 · 0.27331 · CUTLASS EVT | 347.06 / 356.84 · 0.29472 · Triton |
| Prefill O | 204.39 / 214.58 · 0.32125 · TVM TIRx | 367.42 / 372.57 · 0.18621 · CUTLASS EVT | 633.65 / 636.86 · 0.10824 · CUTLASS |
| Prefill Gate / GateUp | 176.99 / 216.89 · 1.33987 · TVM TIRx | 309.91 / 343.54 · 1.53822 · CUTLASS EVT | 374.70 / 390.17 · 1.28602 · Triton |
| Prefill Down | 106.17 / 108.19 · 2.22691 · TVM TIRx | 317.84 / 327.06 · 0.75006 · CUTLASS EVT | 673.60 / 683.41 · 0.35403 · cuBLASLt |
| Decode Q | 0.1859 / 0.2375 · 0.18619 · Triton | 0.3476 / 0.4310 · 0.09518 · Triton | 0.6389 / 0.6578 · 0.05240 · Triton |
| Prefill Linear Core | 131.56 / 132.33 · 217.30090 · Linear Core | 284.05 / 286.54 · 99.83290 · Linear Core | 492.10 / 494.60 · 58.12912 · Linear Core |
| Decode Linear Core | 0.2457 / 0.2459 · 61.05201 · Linear Core | 0.4906 / 0.4909 · 30.59643 · Linear Core | 0.8444 / 0.8449 · 17.77900 · Linear Core |

### 查询与离线构建 / Query and rebuild

下例查询 FP8 Prefill QKV 的逐 token × 输出通道合同。首先核对 workload 中的形状、步长、缩放和写回。按 winner.config 的原生配置与 winner.binding 的实现身份加载对应版本。source.batch 用顶层 sources 解码，source.line 是原账本的一起始行号。aliases 保存同一合同的历史键。表内含 cuBLASLt 固定算法 token 和 TIRx 工件哈希。

```bash
python3 - <<'PYQ'
import json
with open("backend/thor_l1_lookup.json", encoding="utf-8") as stream:
    lookup = json.load(stream)
row = next(p for p in lookup["operator_table"]
           if p["id"] == "fp8/prefill/qkv/2048/default")
winner = row["winner"]
print(winner["backend"], winner["config"], winner["timing"]["median_ms"])
PYQ

mkdir -p dist
python3 backend/build_roofline_data.py --output dist/roofline.json
cmp backend/roofline.json dist/roofline.json
python3 backend/build_standalone.py --report dist/roofline.json --output dist/index.html
```
