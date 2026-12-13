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

## Jetson AGX Orin 64 GB 最终 L1 数据

SM87，16 SM，JetPack 6.2.1，CUDA 12.6.68。Meta-Llama-3-8B 和 WikiText-2 的 B1 主榜使用 2048 token Prefill 和真实 KV 缓存的两步 Decode。整数投影从预打包 W8A8 / W4A4 输入计至 BF16 写回。整数方阵按 INT32 输出单独计量。NVIDIA 公布该型号带宽为 204.8 GB/s，GPU Tensor Core 的 INT8 峰值为 85 TOPS（稠密）和 170 TOPS（稀疏），FP16 峰值约为 43 TFLOP/s（稠密）和 85 TFLOP/s（稀疏）。本图使用稠密 INT8 峰值。[NVIDIA Jetson Orin 规格](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/)。

BF16 的 **42.6 TFLOP/s** 为推算理论上限，采用 Orin 的 64 个 Tensor Core、1.3 GHz 及 BF16 与 FP16 同速的假设。INT4 的 **170.4 TOPS** 为推算参考线，假设原生稠密 W4A4 的每周期吞吐为 INT8 的两倍。这两项是架构推算，INT4 参考线的每周期速率尚未在 Orin 上独立标定。[Orin Tensor Core 运算率](https://forums.developer.nvidia.com/t/the-tensor-core-performance-detail-of-jetson-agx-orin-32gb/253499/14) · [Ampere 白皮书](https://images.nvidia.com/aem-dam/en-zz/Solutions/geforce/ampere/pdf/NVIDIA-ampere-GA102-GPU-Architecture-Whitepaper-V1.pdf#page=15)。

达成率为实测平均吞吐除以该点的 Roofline 值。分母取峰值算力与算术强度乘以 204.8 GB/s 两者中的较小值。INT4 标为相对参考线达成率。

### 自动调优

汇总 CUTLASS Profiler、CUTLASS 上游 GEMV / EVT / Stream-K 适配、cuBLASLt Heuristic 和 Triton 官方 `triton.autotune`。搜索按 SM 数、共享内存、寄存器、对齐和 32 MiB 工作区约束裁剪。归档按同合同正式 21 轮的最低有效 P50 选一个配置。TVM 缺少已验证的 SM87 高性能上游模板。现有 Triton 和 cuBLASLt 适配不支持 packed INT4。

### 最终性能

每精度展示 9 点，共 27 点。图中 Mean 为逐样本吞吐的算术平均，GEMM 与 GEMV 使用有效 2MNK。Linear Core 使用实测完整策略的 225 个投影事件时长，Decode 取两步均值。

| 默认点 | 精度 | Mean | Max | P50（ms） | 实现 |
| --- | --- | ---: | ---: | ---: | --- |
| Square 4096³ | BF16 | 30.079 TFLOP/s | 33.502 TFLOP/s | 4.201376 | cutlass_profiler |
| Square 8192³ | BF16 | 33.299 TFLOP/s | 33.373 TFLOP/s | 33.014977 | cublaslt |
| Prefill-Q | BF16 | 37.619 TFLOP/s | 38.589 TFLOP/s | 1.828000 | cublaslt |
| Prefill-O | BF16 | 36.624 TFLOP/s | 38.395 TFLOP/s | 1.823360 | cublaslt |
| Prefill-Gate | BF16 | 31.268 TFLOP/s | 33.273 TFLOP/s | 7.335424 | triton |
| Prefill-Down | BF16 | 31.160 TFLOP/s | 31.190 TFLOP/s | 7.717504 | cublaslt |
| Decode-Q | BF16 | 0.161 TFLOP/s | 0.162 TFLOP/s | 0.207936 | gemv |
| Prefill Linear Core | BF16 | 28.450 TFLOP/s | 32.507 TFLOP/s | 1072.698850 | Linear Core |
| Decode Linear Core | BF16 | 0.151 TFLOP/s | 0.165 TFLOP/s | 92.426656 | Linear Core |
| Square 4096³ | INT8 | 52.440 TOPS | 62.652 TOPS | 2.241056 | cutlass_profiler |
| Square 8192³ | INT8 | 57.908 TOPS | 63.049 TOPS | 17.561024 | cutlass_profiler |
| Prefill-Q | INT8 | 62.623 TOPS | 64.722 TOPS | 1.107968 | cutlass |
| Prefill-O | INT8 | 61.668 TOPS | 64.160 TOPS | 1.115424 | cutlass |
| Prefill-Gate | INT8 | 64.010 TOPS | 64.358 TOPS | 3.758240 | cutlass |
| Prefill-Down | INT8 | 68.322 TOPS | 68.467 TOPS | 3.518464 | cublaslt |
| Decode-Q | INT8 | 0.282 TOPS | 0.287 TOPS | 0.119168 | gemv |
| Prefill Linear Core | INT8 | 53.171 TOPS | 60.815 TOPS | 556.214176 | Linear Core |
| Decode Linear Core | INT8 | 0.262 TOPS | 0.272 TOPS | 55.678112 | Linear Core |
| Square 4096³ | INT4 | 117.548 TOPS | 121.443 TOPS | 1.170912 | cutlass_profiler |
| Square 8192³ | INT4 | 98.013 TOPS | 113.902 TOPS | 10.346560 | cutlass |
| Prefill-Q | INT4 | 116.569 TOPS | 124.132 TOPS | 0.593824 | cutlass |
| Prefill-O | INT4 | 117.509 TOPS | 124.492 TOPS | 0.589440 | cutlass |
| Prefill-Gate | INT4 | 125.549 TOPS | 125.817 TOPS | 1.915616 | evt |
| Prefill-Down | INT4 | 121.862 TOPS | 127.766 TOPS | 1.922656 | cutlass |
| Decode-Q | INT4 | 0.454 TOPS | 0.459 TOPS | 0.073824 | cutlass |
| Prefill Linear Core | INT4 | 110.183 TOPS | 122.634 TOPS | 249.934399 | Linear Core |
| Decode Linear Core | INT4 | 0.431 TOPS | 0.462 TOPS | 34.682768 | Linear Core |

### 静态查询

[AGX L1 静态查找表](backend/agx_l1_lookup.json) 包含 182 个 GEMM / GEMV 合同和 6 个实测 Linear Core 组合。用 `lookup_id` 从图点定位查找表。其余 B1 投影、B64、双标量和纯核诊断可通过查找表查询。

```bash
jq '.operators[] | select(.phase == "decode" and .precision == "INT8" and .batch == 1 and .scale == "row_col" and (.operator | endswith(".k_proj")))' backend/agx_l1_lookup.json
```

冻结库和 cubin 用相对实验路径及 SHA-256 定位，参数沿用后端 ABI。表内只发布配置、汇总统计和来源行号。
