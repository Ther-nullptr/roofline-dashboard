"""Build Thor T5000 Roofline data from local timing ledgers (standard library only)."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import statistics
import sys


DEFAULT_RUNS_DIR = Path(os.environ.get("THOR_ROOFLINE_RUNS_DIR", "runs")).expanduser()
DEFAULT_MMA_RUN = DEFAULT_RUNS_DIR / "20261208T164133Z_mma_20sm_fixed"
DEFAULT_ROOFLINE_RUN = DEFAULT_RUNS_DIR / "20261203T065610Z_roofline"
DEFAULT_ALIGNED_RUN = DEFAULT_RUNS_DIR / "20261206T084617Z_thor_pinned_alignment"
DEFAULT_DISPATCH_RUN = DEFAULT_RUNS_DIR / "20261207T162924Z_nvfp4_dispatch"

WEIGHT_BYTES = {"BF16": 2.0, "FP8": 1.0, "NVFP4": 0.5}
# Historical 20-SM pure MMA CUDA Event pulses with unchanged OC3 counters.
INSTANTANEOUS_MMA_TFLOPS = {"BF16": 256.09, "FP8": 513.10, "NVFP4": 1026.89}
OFFICIAL_CEILINGS = {
    "bandwidth_gbs": 273.0,
    "BF16": None,  # Manufacturer datasheet leaves BF16 dense MAXN peak unspecified
    "FP8": 517.0,
    "NVFP4": 1035.0,
}


def _read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        return [
            (f"{path.parent.name}/{path.name}:{line_number}", json.loads(line))
            for line_number, line in enumerate(stream, 1)
            if line.strip()
        ]


def _record(records, **fields):
    for source, row in records:
        if all(row.get(key) == value for key, value in fields.items()):
            return source, row
    raise ValueError(f"No timing record matches {fields}")


def _gemm_flops(shape):
    m, n, k = shape
    return 2 * m * n * k


def _nvfp4_bytes(rows, columns):
    # Two E2M1 codes per byte and one UE4M3 byte per K16 block.
    return (rows * columns + 1) // 2 + rows * ((columns + 15) // 16)


def _gemm_bytes(precision, shape, *, scalar_fp8=False):
    """Logical traffic for prepared A/B, input scales and one BF16 write (beta=0)."""
    m, n, k = shape
    output = 2 * m * n
    if precision == "NVFP4":
        return _nvfp4_bytes(m, k) + _nvfp4_bytes(n, k) + output
    if precision == "FP8":
        scales = 8 if scalar_fp8 else 4 * (m + n)
        return (m + n) * k + scales + output
    return 2 * (m + n) * k + output


def _gemm_tflops(shape, ms):
    return _gemm_flops(shape) / (ms * 1e9)


def _gemm_point(precision, key, name, shape, measurement, *, zone="compute", logical_bytes=None, note=None):
    m, n, k = shape
    source, tflops = measurement
    if logical_bytes is None:
        logical_bytes = _gemm_bytes(precision, shape)
    point = {
        "id": f"{precision.lower()}_{key}",
        "name": name,
        "zone": zone,
        "zone_label": {"bandwidth": "带宽受限区", "transition": "Prefill 过渡区", "compute": "算力受限区"}[zone],
        "phase": "decode" if zone == "bandwidth" else "prefill",
        "shape": f"{m}×{n}×{k}",
        "m": m,
        "ai": round(_gemm_flops(shape) / logical_bytes, 2 if m == 1 else 1),
        "tflops": round(tflops, 3 if m == 1 else 2),
        "source": source,
    }
    if note is not None:
        point["note"] = note
    return point


def _selected_gemm(records, precision, role, shape, scope, finalist, *, paired_baseline=False):
    cold = shape[0] == 1
    source, row = _record(
        records, experiment="phase1_shape", status="complete", precision=precision,
        role=role, shape=list(shape), scope=scope, cache="cold" if cold else "warm",
    )
    for candidate in row["finalists"]:
        if candidate["name"].startswith(finalist) and candidate["numeric"]["passed"]:
            # Use the interleaved anchor samples when quoting a retained kernel from a pair.
            samples = candidate["baseline_ms" if paired_baseline else "samples_ms"]
            protocol = "冷态单投影短窗配对测试" if cold else "热态单投影短窗配对测试"
            return f"2026-12-08 UTC · Thor T5000 {protocol}", _gemm_tflops(shape, statistics.median(samples))
    raise ValueError(f"No validated finalist {finalist!r} in {source}")


def _square_points(audit_run, square_run, dispatch_run):
    # The BF16-output audit has a separate cuBLASLt column for scalar FP8.
    input_scales = {
        "BF16": ("none", "none"),
        "FP8": ("scalar", "SCALAR_32F"),
        "NVFP4": ("block16_ue4m3", "VEC16_UE4M3"),
    }
    scaling_note = {
        "BF16": "BF16 输入，无缩放。",
        "FP8": "E4M3 输入，scalar scale。",
        "NVFP4": "E2M1 输入，K16 UE4M3 块缩放。",
    }
    path = audit_run / "comparison.csv"
    rows = [(f"{audit_run.name}/{path.name}:{i}", row) for i, row in enumerate(_load_csv(path), 2)]
    _, square = _record(
        _read_jsonl(square_run / "results.jsonl"), experiment="square_confirmation", stage="deployed_default",
        winner="dynamic8_along_m", qualified=True,
    )
    _, dispatch = _record(
        _read_jsonl(dispatch_run / "results.jsonl"), experiment="nvfp4_dispatch_shape", shape=[4096] * 3,
    )
    points = {}
    for precision in ("BF16", "FP8", "NVFP4"):
        for size in (4096, 8192):
            shape = (size,) * 3
            contract = dict(precision=precision, m=str(size), n=str(size), k=str(size),
                            output_dtype="BF16", output_layout="row")
            hot_source, hot = _record(rows, cache="hot", **contract)
            cold_source, cold = _record(rows, cache="cold", **contract)
            lt_column = "lt_scalar_fp8" if precision == "FP8" else "lt"
            for source, row in ((hot_source, hot), (cold_source, cold)):
                actual_scales = row["cutlass_input_scaling"], row[f"{lt_column}_input_scaling"]
                if (row["cutlass_status"] != "measured" or row[f"{lt_column}_status"] != "ok"
                        or actual_scales != input_scales[precision]):
                    raise ValueError(f"Missing verified square backend or input scaling in {source}")

            def throughput(row, backend):
                return _gemm_tflops(shape, float(row[f"{backend}_median_ms"]))

            cutlass = throughput(hot, "cutlass")
            lt = throughput(hot, lt_column)
            if lt > cutlass:
                backend = f"cuBLASLt {hot[f'{lt_column}_kernel']}"
            else:
                signature = hot["cutlass_kernel"]
                dimensions = re.search(r"_(\d+)x(\d+)x(\d+)_.*_(\d+sm)$", signature)
                if dimensions is None:
                    raise ValueError(f"Missing CUTLASS tile or SM count in {hot_source}")
                tile = "×".join(dimensions.group(1, 2, 3))
                backend = f"CUTLASS Profiler {tile} {dimensions.group(4).upper()}"
                if "_void_" in signature:
                    backend += "（void C）"
            source = "2026-12-03 UTC · Thor T5000 热态及冷态方阵 GEMM 后端对比"
            tflops = max(cutlass, lt)
            native_note = ""
            if precision == "BF16":
                native_note = (f"自编译 CUTLASS 热态 {throughput(hot, 'native'):.2f}，"
                               f"冷态 {throughput(cold, 'native'):.2f} TFLOP/s。")
            if precision == "NVFP4" and size == 4096:
                native = _gemm_tflops(shape, statistics.median(dispatch["samples"]["sw8"]))
                native_note = ("原看板自编译 CUTLASS 256×256×256 2SM 4-stage DynamicPersistent（swizzle=8，沿 M），"
                               f"热态 {native:.2f} TFLOP/s。")
                source += "。旧值来自 2026-12-07 UTC 的热态 CUTLASS 调度测试。"
            elif precision == "NVFP4":
                backend = "自编译 CUTLASS 256×256×256 2SM 4-stage DynamicPersistent（swizzle=8，沿 M）"
                tflops = _gemm_tflops(shape, square["metrics"]["final_default"]["median_ms"])
                source = f"2026-12-07 UTC · Thor T5000 热态 CUTLASS 调度复测。其他后端来自 {source}。"

            scalar_fp8 = precision == "FP8"
            name = f"Square {size}³ ({size}×{size}×{size})"
            point = _gemm_point(precision, f"square_{size}", name, shape, (source, tflops),
                                logical_bytes=_gemm_bytes(precision, shape, scalar_fp8=scalar_fp8))
            point["note"] = (
                f"主值为热态 {backend}。{scaling_note[precision]}预打包，FP32 累加，BF16 行主序输出，β=0。"
                f"热态对照为 CUTLASS Profiler {cutlass:.2f}，"
                f"cuBLASLt {hot[f'{lt_column}_kernel']} {lt:.2f}。冷态对照为 CUTLASS Profiler {throughput(cold, 'cutlass'):.2f}，"
                f"cuBLASLt {cold[f'{lt_column}_kernel']} {throughput(cold, lt_column):.2f}。单位 TFLOP/s。"
                f"{native_note}"
            )
            points[precision, size] = point
    return points


def _steady_tflops(row):
    warmup = int(row.get("warmup_windows", 2))
    windows = row["window_ms"][warmup:]
    median_ms = statistics.median(windows)
    ops = float(row["ops_per_call"]) * int(row["calls_per_window"])
    return ops / (median_ms * 1e-3) / 1e12


def _load_csv(path: Path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _measured_roofline(mma_run):
    records = _read_jsonl(mma_run / "results.jsonl")
    summaries = [row for _, row in records if row.get("phase") == "run_summary"]
    if summaries:
        _, complete = _record(records, phase="complete")
        peaks = {}
        for precision in WEIGHT_BYTES:
            rounds = [row for row in summaries if row["precision"] == precision]
            tail_flops = sum(row["tail_flops"] for row in rounds)
            tail_ms = sum(row["tail_ms"] for row in rounds)
            if tail_ms <= 0:
                raise ValueError(f"Missing sustained MMA time for {precision} in {mma_run}")
            peaks[precision] = tail_flops / (tail_ms * 1e9)
        # The fixed-work MMA ledger carries forward the original measured streaming bandwidth.
        return float(complete["bandwidth_gb_s"]), peaks

    # Preserve the original calibration format for explicit --mma-run overrides.
    bandwidth = max(
        float(row["gbps"])
        for _, record in records if record.get("phase") == "confirm" for row in record["rows"]
    )
    peaks = {
        row["precision"]: _steady_tflops(row)
        for _, record in records if record.get("phase") == "mma-confirm"
        for row in record["rows"] if row["precision"] in WEIGHT_BYTES
    }
    return bandwidth, peaks


def build_report(mma_run: Path, roofline_run: Path, aligned_run: Path, dispatch_run=None):
    measured_bw, measured_peaks = _measured_roofline(mma_run)
    legacy = _load_csv(roofline_run / "comparison.csv")
    runs = roofline_run.parent
    dispatch_run = dispatch_run if dispatch_run is not None else runs / DEFAULT_DISPATCH_RUN.name
    selection = _read_jsonl(runs / "20261208T173812Z_uniform_shape_selection" / "results.jsonl")
    closeout = _read_jsonl(runs / "20261209T011906Z_bf16_model_closeout" / "results.jsonl")
    frontier = _read_jsonl(runs / "20261208T142750Z_fp8_frontier" / "results.jsonl")
    squares = _square_points(runs / "20261203T164327Z_87107_gemm_audit",
                             runs / "20261207T143001Z_nvfp4_square_swizzle", dispatch_run)
    _, aligned = _record(_read_jsonl(aligned_run / "results.jsonl"),
                                      experiment="aligned_production_profile", status="complete", batch=1, position=2048)
    _, fp8 = _record(
        [(source, row) for source, row in frontier if row.get("identity", {}).get("recipe") == "FP8-RTN-optimized"],
        experiment="fp8_prefill_profile", status="complete", body_rows=2048,
    )

    # Build ceilings dict (both measured and official)
    ceilings = {}
    for key, bw, peaks in (
        ("measured", measured_bw, measured_peaks),
        ("official", OFFICIAL_CEILINGS["bandwidth_gbs"], OFFICIAL_CEILINGS),
    ):
        bw_tbps = bw / 1000.0
        ceilings[key] = {
            "label": "本机实测持续上限" if key == "measured" else "官方理论上限",
            "bandwidth_gbs": round(bw, 2),
            "precisions": {
                p: (
                    None
                    if peaks[p] is None
                    else {
                        "roof_tflops": round(peaks[p], 2),
                        "weight_bytes": WEIGHT_BYTES[p],
                        "ridge_ai": round(peaks[p] * 1000.0 / bw, 1),
                        "ridge_m": round(peaks[p] * WEIGHT_BYTES[p] / (2.0 * bw_tbps), 1),
                    }
                )
                for p in ("NVFP4", "FP8", "BF16")
            },
        }

    decode = (1, 4096, 4096)
    q_o = (2048, 4096, 4096)
    gate = (2048, 14336, 4096)
    down = (2048, 4096, 14336)
    bare = "prepacked GEMM/GEMV"
    bf16_scope = "GEMM/GEMV"

    def historical_core(precision, m):
        recipe = "FP4" if precision == "NVFP4" else precision
        is_decode = m == 1
        phase = "decode" if is_decode else "prefill"
        for row in legacy:
            if (row["kind"], row["scope"], row["precision"], row["recipe"], row["phase"]) == (
                "model", "clean_e2e", precision, recipe, phase,
            ):
                break
        else:
            raise ValueError(f"Missing historical {precision} {phase} Linear Core in {roofline_run}")
        digits = (3 if precision == "NVFP4" else 4) if is_decode else 2
        return {
            "id": f"{precision.lower()}_{'decode_m1' if is_decode else 'prefill_core'}",
            "name": "Decode M=1 (整模 Linear Core)" if is_decode else "Prefill 整模 Linear Core",
            "zone": "bandwidth" if is_decode else "compute",
            "zone_label": "带宽受限区" if is_decode else "算力受限区",
            "phase": phase,
            "shape": f"M={m} · 225 Linear",
            "m": m,
            "ai": round(float(row["dram_intensity"] or row["intensity"]), 2 if is_decode else 1),
            "tflops": round(float(row["flops"]) / (float(row["core_ms"]) * 1e9), digits),
            "source": "2026-12-02 UTC · Thor T5000 Llama 3 8B 整模 Linear Core 计时",
        }

    aligned_source = "2026-12-06 UTC · Thor T5000 Llama 3 8B NVFP4 单请求 Prefill 性能分析"

    def nvfp4_profile_point(role, name, shape, **kwargs):
        row = aligned["operator"][role]
        return _gemm_point("NVFP4", f"prefill_{role}", name, shape,
                           (aligned_source, row["flops"] / (row["ms"] * 1e9)), **kwargs)

    # Fused FC1 reads one packed A and the combined Gate/Up weights, then writes packed SwiGLU for Down.
    fc1 = (2048, 28672, 4096)
    fc1_bytes = _nvfp4_bytes(fc1[0], fc1[2]) + _nvfp4_bytes(fc1[1], fc1[2]) + _nvfp4_bytes(fc1[0], fc1[1] // 2)
    nvfp4_fc1 = nvfp4_profile_point("fc1", "Prefill-Fused FC1 (Gate/Up+SiLU)", fc1,
                                   zone="compute", logical_bytes=fc1_bytes)
    nvfp4_fc1["shape"] = "2048×14336×4096 (×2)"
    nvfp4_fc1["note"] = (
        "整模前向中，FC1、SwiGLU 与输出打包融合为一次调用。"
        "AI 按打包输入、Gate/Up 权重和写给 Down 的 NVFP4 SwiGLU 张量估算。"
    )
    nvfp4_core = historical_core("NVFP4", 2048)
    nvfp4_core.update(
        zone="transition",
        zone_label="Prefill 过渡区",
        tflops=round(sum(op["flops"] for op in aligned["operator"].values()) / (aligned["linear_core_ms"] * 1e9), 2),
        source=aligned_source,
        note="整模 Prefill 核心计时。AI 沿用按逻辑 Linear 统计的历史张量流量估算。",
    )
    nvfp4_points = [
        historical_core("NVFP4", 1),
        _gemm_point("NVFP4", "decode_q", "Decode-Q (1×4096×4096)", decode,
                    _selected_gemm(selection, "NVFP4", "q", decode, bare, "NVFP4 c0/scheduler0/sw0/r0/d0"),
                    zone="bandwidth",
                    note="扫过 256 MiB 驱逐 L2 后的预打包裸核 P50。CUTLASS 128×128×256 1SM，5 级流水线，swizzle=1。"),
        nvfp4_profile_point("qkv", "Prefill-QKV (2048×6144×4096)", (2048, 6144, 4096), zone="transition",
                            note="整模前向中，合并 QKV 采用 CUTLASS 256×256×256 2SM，3 级流水线，swizzle=1。"),
        nvfp4_profile_point("o", "Prefill-O (2048×4096×4096)", q_o, zone="transition",
                            note="整模前向采用 cuBLASLt 66，tile=23 stages=37 splitK=1。"),
        nvfp4_fc1,
        nvfp4_core,
        nvfp4_profile_point("down", "Prefill-Down (2048×4096×14336)", down,
                            note="整模前向采用 cuBLASLt 66，tile=23 stages=37 splitK=1。"),
        squares["NVFP4", 4096],
        squares["NVFP4", 8192],
    ]

    fp8_flops = sum(op["flops"] for op in fp8["operator"].values())
    fp8_core_ms = statistics.median(sample["native_ms"]["linear_core"] for sample in fp8["samples"])
    fp8_bytes = sum(_gemm_bytes("FP8", op["shape"]) * op["physical_calls"] for op in fp8["dispatch"].values())
    fp8_core = {
        "id": "fp8_prefill_core",
        "name": "Prefill 整模 Linear Core",
        "zone": "compute",
        "zone_label": "算力受限区",
        "phase": "prefill",
        "shape": f"M={fp8['body_rows']} · {fp8['logical_linears']} Linear",
        "m": fp8["body_rows"],
        "ai": round(fp8_flops / fp8_bytes, 1),
        "tflops": round(fp8_flops / (fp8_core_ms * 1e9), 2),
        "source": "2026-12-08 UTC · Thor T5000 Llama 3 8B FP8 RTN 单请求 Prefill Linear Core 计时",
        "note": "批大小 1，QKV 与 Gate/Up 分别合并。AI 按实际投影的预打包输入、缩放和 BF16 写回估算。",
    }
    fp8_q = _gemm_point("FP8", "prefill_q", "Prefill-Q (2048×4096×4096)", q_o,
                       _selected_gemm(selection, "FP8", "q", q_o, bare, "FP8 7 "),
                       note="热态预打包裸核 P50。拆分参考采用 CUTLASS 256×256×128 2SM（swizzle=1，void C）。整模采用合并 QKV。")
    fp8_o = _gemm_point(
        "FP8", "prefill_o", "Prefill-O (2048×4096×4096)", q_o,
        _selected_gemm(selection, "FP8", "o", q_o, bare, "FP8 14 "),
        note=("热态预打包裸核 P50。批大小 64 采用 CUTLASS 256×256×128 2SM（swizzle=8，void C），"
              "批大小 1 保留 CUTLASS 128×256×128 1SM（swizzle=4，void C）。稳定收益来自含输入打包的配对。"),
    )
    fp8_points = [
        historical_core("FP8", 1),
        _gemm_point("FP8", "decode_q", "Decode-Q (1×4096×4096)", decode,
                    _selected_gemm(selection, "FP8", "q", decode, bare, "FP8 GEMV 8w/32l/4B", paired_baseline=True),
                    zone="bandwidth", note="扫过 256 MiB 驱逐 L2 后的预打包裸核 P50。沿用 CUDA GEMV 4w/32l/16B。"),
        squares["FP8", 4096],
        fp8_q,
        fp8_o,
        fp8_core,
        _gemm_point("FP8", "prefill_gate", "Prefill-Gate/Up (2048×14336×4096)", gate,
                    _selected_gemm(selection, "FP8", "gate", gate, bare, "FP8 7 "),
                    note="热态预打包裸核 P50。拆分参考采用 CUTLASS 256×256×128 2SM（swizzle=1，void C）。整模合并 Gate/Up。"),
        _gemm_point("FP8", "prefill_down", "Prefill-Down (2048×4096×14336)", down,
                    _selected_gemm(selection, "FP8", "down", down, bare, "FP8 6 ", paired_baseline=True),
                    note="热态预打包裸核 P50。沿用 CUTLASS 256×256×128 2SM（swizzle=4，void C）。"),
        squares["FP8", 8192],
    ]

    def bf16_closeout(role):
        _, row = _record(reversed(closeout), experiment="micro", status="complete", load="B1", phase="prefill",
                              role=f"{role}_proj", shape=list(q_o), cache="warm")
        source = "2026-12-09 UTC · Thor T5000 Llama 3 8B 单请求 Prefill 真实输入复测"
        return source, _gemm_tflops(q_o, row["medians_ms"]["torch"])

    bf16_core = historical_core("BF16", 2048)
    bf16_core["note"] = "PyTorch 整模 Linear Core 计时。后续整模对照测量的是完整 Prefill 墙钟。"
    bf16_points = [
        historical_core("BF16", 1),
        _gemm_point("BF16", "decode_q", "Decode-Q (1×4096×4096)", decode,
                    _selected_gemm(selection, "BF16", "q", decode, bf16_scope, "old native 2 "),
                    zone="bandwidth", note="扫过 256 MiB 驱逐 L2 后的裸核 P50。自编译 CUTLASS 128×128×128（swizzle=4，void C）。"),
        squares["BF16", 4096],
        _gemm_point("BF16", "prefill_q", "Prefill-Q (2048×4096×4096)", q_o, bf16_closeout("q"),
                    note="批大小 1，真实模型输入，热态单投影 P50。沿用 PyTorch Linear。"),
        _gemm_point("BF16", "prefill_o", "Prefill-O (2048×4096×4096)", q_o, bf16_closeout("o"),
                    note="批大小 1，真实模型输入，热态单投影 P50。沿用 PyTorch Linear。"),
        bf16_core,
        _gemm_point("BF16", "prefill_gate", "Prefill-Gate/Up (2048×14336×4096)", gate,
                    _selected_gemm(selection, "BF16", "gate", gate, bf16_scope, "Lt id=66 tile=23 ", paired_baseline=True),
                    note="热态单投影 P50。PyTorch 与 cuBLASLt 66（tile=23 stages=35 splitK=1）持平，保留 PyTorch。"),
        _gemm_point("BF16", "prefill_down", "Prefill-Down (2048×4096×14336)", down,
                    _selected_gemm(selection, "BF16", "down", down, bf16_scope, "Lt id=66 tile=513 "),
                    note="热态单投影 P50。采用 cuBLASLt 66，tile=513 stages=35 splitK=1。"),
        squares["BF16", 8192],
    ]

    short_windows = [("FP8", fp8_q), ("FP8", fp8_o)]
    short_windows.extend((precision, point) for (precision, _), point in squares.items())
    for precision, point in short_windows:
        sustained = measured_peaks[precision]
        if point["tflops"] > sustained:
            peak = f"历史瞬时纯 MMA {INSTANTANEOUS_MMA_TFLOPS[precision]:.2f} TFLOP/s"
            official = OFFICIAL_CEILINGS[precision]
            if official is not None:
                peak += f"、官方稠密峰值 {official:g} TFLOP/s"
            point["note"] += (
                f"单算子短窗 P50 可高于持续纯 MMA 屋顶（{sustained:.2f} TFLOP/s），短窗算力参照为{peak}。"
                "持续屋顶用于整模连续运行和长时稳态压测。本点缺少逐样本 OC3 计数。"
            )

    return {
        "schema": "thor-roofline-web-v2",
        "hardware": {"id": "nvidia-thor", "name": "NVIDIA Thor"},
        "title": "NVIDIA Thor Roofline · 单算子吞吐分析",
        "ceilings": ceilings,
        "operators": {
            "NVFP4": nvfp4_points,
            "FP8": fp8_points,
            "BF16": bf16_points,
        },
    }


def add_source_arguments(parser):
    parser.add_argument("--mma-run", type=Path, default=DEFAULT_MMA_RUN, help="20-SM steady MMA run directory (defaults under THOR_ROOFLINE_RUNS_DIR or ./runs)")
    parser.add_argument("--roofline-run", type=Path, default=DEFAULT_ROOFLINE_RUN, help="Calibrated roofline run directory (other timing runs live alongside it)")
    parser.add_argument("--aligned-run", type=Path, default=DEFAULT_ALIGNED_RUN, help="Pinned alignment run directory")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_arguments(parser)
    parser.add_argument("-o", "--output", type=Path, help="Optional output JSON path (defaults to stdout)")
    args = parser.parse_args()
    try:
        report = build_report(args.mma_run, args.roofline_run, args.aligned_run)
        payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        if args.output:
            args.output.write_text(payload, encoding="utf-8")
        else:
            sys.stdout.write(payload)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Cannot build roofline report: {error}\n")


if __name__ == "__main__":
    main()
