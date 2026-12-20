"""Build the bundled report or import a historical Thor lookup or raw data.

Only an explicit --l1-lookup replaces published points with historical selections.
Raw experiment directories are only used when all four are provided.
"""

import argparse
import csv
import json
from pathlib import Path
import re
import statistics
import sys


DATA_DIR = Path(__file__).resolve().parent
WEIGHT_BYTES = {"BF16": 2.0, "FP8": 1.0, "NVFP4": 0.5}
PRIVATE_L1_SCHEMA = "thor-l1-final-v1"
PUBLIC_L1_SCHEMA = "thor-l1-public-v2"
SOURCE_BATCHES = {"study": "S", "joint": "J", "adaptive": "A"}
NVFP4_THEORETICAL_TFLOPS = 1035.0
OFFICIAL_CEILINGS = {
    "bandwidth_gbs": 273.0,
    "BF16": NVFP4_THEORETICAL_TFLOPS / 4,  # Derived Thor 16-bit theoretical peak
    "FP8": 517.0,
    "NVFP4": NVFP4_THEORETICAL_TFLOPS,
}


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _steady_tflops(row):
    warmup = int(row.get("warmup_windows", 2))
    windows = row["window_ms"][warmup:]
    median_ms = statistics.median(windows)
    ops = float(row["ops_per_call"]) * int(row["calls_per_window"])
    return ops / (median_ms * 1e-3) / 1e12


def _load_csv(path: Path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _csv_intensity(rows, precision, kind, recipe_substr, m):
    for row in rows:
        if (row.get("precision") == precision and row.get("kind") == kind
                and recipe_substr in row.get("recipe", "")
                and (not m or int(float(row.get("m") or 0)) == m)):
            val = row.get("dram_intensity") or row.get("intensity")
            if val:
                return float(val)
    return None


def _max_csv_tflops(rows, precision, kind, scope, recipe_substr, m):
    vals = []
    for row in rows:
        if (row.get("precision") == precision and row.get("kind") == kind
                and row.get("scope") == scope and recipe_substr in row.get("recipe", "")
                and int(float(row.get("m") or 0)) == m):
            t = row.get("core_tflops") if kind == "model" else row.get("tflops")
            if t:
                vals.append(float(t))
    return max(vals) if vals else None


def build_report(mma_run: Path, roofline_run: Path, aligned_run: Path, dispatch_run: Path = None):
    if not all((mma_run, roofline_run, aligned_run, dispatch_run)):
        raise ValueError("Raw measurements require --mma-run, --roofline-run, --aligned-run and --dispatch-run")
    mma_records = _read_jsonl(mma_run / "results.jsonl")
    bw_row = max(
        (row for rec in mma_records if rec.get("phase") == "confirm" for row in rec.get("rows", [])),
        key=lambda r: r["gbps"],
    )
    measured_bw = float(bw_row["gbps"])

    measured_peaks = {}
    for rec in mma_records:
        if rec.get("phase") == "mma-confirm":
            for row in rec.get("rows", []):
                if row["precision"] in ("BF16", "FP8", "NVFP4"):
                    measured_peaks[row["precision"]] = _steady_tflops(row)

    csv_rows = _load_csv(roofline_run / "comparison.csv")
    roofline_raw = _read_jsonl(roofline_run / "results.jsonl")

    # Latest NVFP4 aligned production profile (line 125, aligned_production_profile)
    aligned_records = _read_jsonl(aligned_run / "results.jsonl")
    aligned_prefill = next(r for r in aligned_records if r.get("experiment") == "aligned_production_profile")
    op_map = aligned_prefill["operator"]

    # Latest NVFP4 4096^3 from dispatch_run
    dispatch_records = _read_jsonl(dispatch_run / "results.jsonl")
    sq4096_rec = next(r for r in dispatch_records if r.get("experiment") == "nvfp4_dispatch_shape" and r.get("shape") == [4096, 4096, 4096])
    nvfp4_4096_tflops = max(v["tflops"] for v in sq4096_rec["summary"].values() if isinstance(v, dict) and "tflops" in v)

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

    # NVFP4 points (aligned to latest pinned_alignment + dispatch + comparison.csv)
    nvfp4_points = [
        {
            "id": "nvfp4_decode_m1",
            "name": "Decode M=1 (整模 Linear Core)",
            "zone": "bandwidth",
            "zone_label": "带宽受限区",
            "phase": "decode",
            "shape": "M=1 · 225 Linear",
            "m": 1,
            "ai": round(_csv_intensity(csv_rows, "NVFP4", "model", "FP4", 1) or 3.55, 2),
            "tflops": round(_max_csv_tflops(csv_rows, "NVFP4", "model", "clean_e2e", "FP4", 1) or 0.777, 4),
            "source": "Historical model benchmarks",
        },
        {
            "id": "nvfp4_decode_q",
            "name": "Decode-Q (1×4096×4096)",
            "zone": "bandwidth",
            "zone_label": "带宽受限区",
            "phase": "decode",
            "shape": "1×4096×4096",
            "m": 1,
            "ai": round(_csv_intensity(csv_rows, "NVFP4", "historical_operator", "q_proj", 1) or 3.55, 2),
            "tflops": None,
            "status": "pending",
            "note": "原热缓存数据超 100% Roofline，保留位置待冷测替换",
            "source": "pending_cold_l2",
        },
        {
            "id": "nvfp4_prefill_qkv",
            "name": "Prefill-QKV (2048×6144×4096)",
            "zone": "transition",
            "zone_label": "Prefill 过渡区",
            "phase": "prefill",
            "shape": "2048×6144×4096",
            "m": 2048,
            "ai": round(_csv_intensity(csv_rows, "NVFP4", "historical_operator", "q_proj", 2048) or 2221.6, 1),
            "tflops": round(op_map["qkv"]["effective_tflops"], 2),
            "source": "Historical projection alignment",
        },
        {
            "id": "nvfp4_prefill_o",
            "name": "Prefill-O (2048×4096×4096)",
            "zone": "transition",
            "zone_label": "Prefill 过渡区",
            "phase": "prefill",
            "shape": "2048×4096×4096",
            "m": 2048,
            "ai": round(_csv_intensity(csv_rows, "NVFP4", "historical_operator", "o_proj", 2048) or 2221.6, 1),
            "tflops": round(op_map["o"]["effective_tflops"], 2),
            "source": "Historical projection alignment",
        },
        {
            "id": "nvfp4_prefill_fc1",
            "name": "Prefill-Fused FC1 (Gate/Up+SiLU)",
            "zone": "transition",
            "zone_label": "Prefill 过渡区",
            "phase": "prefill",
            "shape": "2048×14336×4096 (×2)",
            "m": 2048,
            "ai": round(_csv_intensity(csv_rows, "NVFP4", "historical_operator", "gate_proj", 2048) or 2493.2, 1),
            "tflops": round(op_map["fc1"]["effective_tflops"], 2),
            "source": "Historical projection alignment",
        },
        {
            "id": "nvfp4_prefill_core",
            "name": "Prefill 整模 Linear Core",
            "zone": "transition",
            "zone_label": "Prefill 过渡区",
            "phase": "prefill",
            "shape": "M=2048 · 225 Linear",
            "m": 2048,
            "ai": round(_csv_intensity(csv_rows, "NVFP4", "model", "FP4", 2048) or 2637.2, 1),
            "tflops": round(aligned_prefill["linear_core_tflops"], 2),
            "source": "Historical projection alignment",
        },
        {
            "id": "nvfp4_prefill_down",
            "name": "Prefill-Down (2048×4096×14336)",
            "zone": "compute",
            "zone_label": "算力受限区",
            "phase": "prefill",
            "shape": "2048×4096×14336",
            "m": 2048,
            "ai": round(_csv_intensity(csv_rows, "NVFP4", "historical_operator", "down_proj", 2048) or 3626.5, 1),
            "tflops": round(op_map["down"]["effective_tflops"], 2),
            "source": "Historical projection alignment",
        },
        {
            "id": "nvfp4_square_4096",
            "name": "Square 4096³ (4096×4096×4096)",
            "zone": "compute",
            "zone_label": "算力受限区",
            "phase": "prefill",
            "shape": "4096×4096×4096",
            "m": 4096,
            "ai": 2730.7,
            "tflops": round(nvfp4_4096_tflops, 2),
            "source": "Historical NVFP4 dispatch",
        },
        {
            "id": "nvfp4_square_8192",
            "name": "Square 8192³ (8192×8192×8192)",
            "zone": "compute",
            "zone_label": "算力受限区",
            "phase": "prefill",
            "shape": "8192×8192×8192",
            "m": 8192,
            "ai": 5461.3,
            "tflops": 560.70,
            "source": "Historical NVFP4 square GEMM",
        },
    ]

    # FP8 historical operator and calibration results
    fp8_4096 = max(r["tflops"] for r in roofline_raw if r.get("kind") == "compute" and r.get("precision") == "FP8" and r.get("m") == 4096 and r.get("n") == 4096)
    fp8_8192 = max(r["tflops"] for r in roofline_raw if r.get("kind") == "compute" and r.get("precision") == "FP8" and r.get("m") == 8192 and r.get("n") == 8192)

    fp8_points = [
        {
            "id": "fp8_decode_m1",
            "name": "Decode M=1 (整模 Linear Core)",
            "zone": "bandwidth",
            "zone_label": "带宽受限区",
            "phase": "decode",
            "shape": "M=1 · 225 Linear",
            "m": 1,
            "ai": round(_csv_intensity(csv_rows, "FP8", "model", "FP8", 1) or 2.0, 2),
            "tflops": round(_max_csv_tflops(csv_rows, "FP8", "model", "clean_e2e", "FP8", 1) or 0.4648, 4),
            "source": "Historical model benchmarks",
        },
        {
            "id": "fp8_decode_q",
            "name": "Decode-Q (1×4096×4096)",
            "zone": "bandwidth",
            "zone_label": "带宽受限区",
            "phase": "decode",
            "shape": "1×4096×4096",
            "m": 1,
            "ai": 2.0,
            "tflops": None,
            "status": "pending",
            "note": "原热缓存数据超 100% Roofline，保留位置待冷测替换",
            "source": "pending_cold_l2",
        },
        {
            "id": "fp8_square_4096",
            "name": "Square 4096³ (4096×4096×4096)",
            "zone": "compute",
            "zone_label": "算力受限区",
            "phase": "prefill",
            "shape": "4096×4096×4096",
            "m": 4096,
            "ai": 1365.3,
            "tflops": round(fp8_4096, 2),
            "source": "Historical Roofline calibration",
        },
        {
            "id": "fp8_prefill_q",
            "name": "Prefill-Q (2048×4096×4096)",
            "zone": "compute",
            "zone_label": "算力受限区",
            "phase": "prefill",
            "shape": "2048×4096×4096",
            "m": 2048,
            "ai": round(_csv_intensity(csv_rows, "FP8", "historical_operator", "q_proj", 2048) or 1637.4, 1),
            "tflops": round(_max_csv_tflops(csv_rows, "FP8", "historical_operator", "core_gemm", "q_proj", 2048) or 125.01, 2),
            "source": "Historical Llama 3 projections",
        },
        {
            "id": "fp8_prefill_o",
            "name": "Prefill-O (2048×4096×4096)",
            "zone": "compute",
            "zone_label": "算力受限区",
            "phase": "prefill",
            "shape": "2048×4096×4096",
            "m": 2048,
            "ai": round(_csv_intensity(csv_rows, "FP8", "historical_operator", "o_proj", 2048) or 1637.4, 1),
            "tflops": round(_max_csv_tflops(csv_rows, "FP8", "historical_operator", "core_gemm", "o_proj", 2048) or 125.02, 2),
            "source": "Historical Llama 3 projections",
        },
        {
            "id": "fp8_prefill_core",
            "name": "Prefill 整模 Linear Core",
            "zone": "compute",
            "zone_label": "算力受限区",
            "phase": "prefill",
            "shape": "M=2048 · 225 Linear",
            "m": 2048,
            "ai": round(_csv_intensity(csv_rows, "FP8", "model", "FP8", 2048) or 1820.9, 1),
            "tflops": round(_max_csv_tflops(csv_rows, "FP8", "model", "clean_e2e", "FP8", 2048) or 176.40, 2),
            "source": "Historical model benchmarks",
        },
        {
            "id": "fp8_prefill_gate",
            "name": "Prefill-Gate/Up (2048×14336×4096)",
            "zone": "compute",
            "zone_label": "算力受限区",
            "phase": "prefill",
            "shape": "2048×14336×4096",
            "m": 2048,
            "ai": round(_csv_intensity(csv_rows, "FP8", "historical_operator", "gate_proj", 2048) or 1910.5, 1),
            "tflops": round(_max_csv_tflops(csv_rows, "FP8", "historical_operator", "core_gemm", "gate_proj", 2048) or 125.14, 2),
            "source": "Historical Llama 3 projections",
        },
        {
            "id": "fp8_prefill_down",
            "name": "Prefill-Down (2048×4096×14336)",
            "zone": "compute",
            "zone_label": "算力受限区",
            "phase": "prefill",
            "shape": "2048×4096×14336",
            "m": 2048,
            "ai": round(_csv_intensity(csv_rows, "FP8", "historical_operator", "down_proj", 2048) or 2293.2, 1),
            "tflops": round(_max_csv_tflops(csv_rows, "FP8", "historical_operator", "core_gemm", "down_proj", 2048) or 45.33, 2),
            "source": "Historical Llama 3 projections",
        },
        {
            "id": "fp8_square_8192",
            "name": "Square 8192³ (8192×8192×8192)",
            "zone": "compute",
            "zone_label": "算力受限区",
            "phase": "prefill",
            "shape": "8192×8192×8192",
            "m": 8192,
            "ai": 2730.7,
            "tflops": round(fp8_8192, 2),
            "source": "Historical Roofline calibration",
        },
    ]

    bf16_4096 = max(r["tflops"] for r in roofline_raw if r.get("kind") == "compute" and r.get("precision") == "BF16" and r.get("m") == 4096 and r.get("n") == 4096)
    bf16_8192 = max(r["tflops"] for r in roofline_raw if r.get("kind") == "compute" and r.get("precision") == "BF16" and r.get("m") == 8192 and r.get("n") == 8192)

    bf16_points = [
        {
            "id": "bf16_decode_m1",
            "name": "Decode M=1 (整模 Linear Core)",
            "zone": "bandwidth",
            "zone_label": "带宽受限区",
            "phase": "decode",
            "shape": "M=1 · 225 Linear",
            "m": 1,
            "ai": round(_csv_intensity(csv_rows, "BF16", "model", "BF16", 1) or 1.0, 2),
            "tflops": round(_max_csv_tflops(csv_rows, "BF16", "model", "clean_e2e", "BF16", 1) or 0.2378, 4),
            "source": "Historical model benchmarks",
        },
        {
            "id": "bf16_decode_q",
            "name": "Decode-Q (1×4096×4096)",
            "zone": "bandwidth",
            "zone_label": "带宽受限区",
            "phase": "decode",
            "shape": "1×4096×4096",
            "m": 1,
            "ai": 1.0,
            "tflops": None,
            "status": "pending",
            "note": "原热缓存数据超 100% Roofline，保留位置待冷测替换",
            "source": "pending_cold_l2",
        },
        {
            "id": "bf16_square_4096",
            "name": "Square 4096³ (4096×4096×4096)",
            "zone": "compute",
            "zone_label": "算力受限区",
            "phase": "prefill",
            "shape": "4096×4096×4096",
            "m": 4096,
            "ai": 682.7,
            "tflops": round(bf16_4096, 2),
            "source": "Historical Roofline calibration",
        },
        {
            "id": "bf16_prefill_q",
            "name": "Prefill-Q (2048×4096×4096)",
            "zone": "compute",
            "zone_label": "算力受限区",
            "phase": "prefill",
            "shape": "2048×4096×4096",
            "m": 2048,
            "ai": round(_csv_intensity(csv_rows, "BF16", "historical_operator", "q_proj", 2048) or 1024.0, 1),
            "tflops": round(_max_csv_tflops(csv_rows, "BF16", "historical_operator", "core_gemm", "q_proj", 2048) or 63.56, 2),
            "source": "Historical Llama 3 projections",
        },
        {
            "id": "bf16_prefill_o",
            "name": "Prefill-O (2048×4096×4096)",
            "zone": "compute",
            "zone_label": "算力受限区",
            "phase": "prefill",
            "shape": "2048×4096×4096",
            "m": 2048,
            "ai": round(_csv_intensity(csv_rows, "BF16", "historical_operator", "o_proj", 2048) or 1024.0, 1),
            "tflops": round(_max_csv_tflops(csv_rows, "BF16", "historical_operator", "core_gemm", "o_proj", 2048) or 63.49, 2),
            "source": "Historical Llama 3 projections",
        },
        {
            "id": "bf16_prefill_core",
            "name": "Prefill 整模 Linear Core",
            "zone": "compute",
            "zone_label": "算力受限区",
            "phase": "prefill",
            "shape": "M=2048 · 225 Linear",
            "m": 2048,
            "ai": round(_csv_intensity(csv_rows, "BF16", "model", "BF16", 2048) or 1110.4, 1),
            "tflops": round(_max_csv_tflops(csv_rows, "BF16", "model", "clean_e2e", "BF16", 2048) or 96.83, 2),
            "source": "Historical model benchmarks",
        },
        {
            "id": "bf16_prefill_gate",
            "name": "Prefill-Gate/Up (2048×14336×4096)",
            "zone": "compute",
            "zone_label": "算力受限区",
            "phase": "prefill",
            "shape": "2048×14336×4096",
            "m": 2048,
            "ai": round(_csv_intensity(csv_rows, "BF16", "historical_operator", "gate_proj", 2048) or 1246.6, 1),
            "tflops": round(_max_csv_tflops(csv_rows, "BF16", "historical_operator", "core_gemm", "gate_proj", 2048) or 64.94, 2),
            "source": "Historical Llama 3 projections",
        },
        {
            "id": "bf16_prefill_down",
            "name": "Prefill-Down (2048×4096×14336)",
            "zone": "compute",
            "zone_label": "算力受限区",
            "phase": "prefill",
            "shape": "2048×4096×14336",
            "m": 2048,
            "ai": round(_csv_intensity(csv_rows, "BF16", "historical_operator", "down_proj", 2048) or 1246.6, 1),
            "tflops": round(_max_csv_tflops(csv_rows, "BF16", "historical_operator", "core_gemm", "down_proj", 2048) or 19.04, 2),
            "source": "Historical Llama 3 projections",
        },
        {
            "id": "bf16_square_8192",
            "name": "Square 8192³ (8192×8192×8192)",
            "zone": "compute",
            "zone_label": "算力受限区",
            "phase": "prefill",
            "shape": "8192×8192×8192",
            "m": 8192,
            "ai": 1365.3,
            "tflops": round(bf16_8192, 2),
            "source": "Historical Roofline calibration",
        },
    ]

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
    parser.add_argument("--dispatch-run", type=Path, help="NVFP4 dispatch measurements")
    parser.add_argument("--mma-run", type=Path, help="20-SM steady MMA run directory")
    parser.add_argument("--roofline-run", type=Path, help="Calibrated roofline run directory")
    parser.add_argument("--aligned-run", type=Path, help="Pinned alignment run directory")


def thor_evidence_kind(precision, point_id):
    name = point_id.removeprefix(precision.lower() + "_")
    if name.startswith("square_"):
        return "calibration"
    if name in ("prefill_core", "decode_m1"):
        return "model_core"
    if precision == "BF16" and name == "prefill_qkv":
        return "estimate"
    if precision == "BF16" and name == "prefill_fc1":
        return "multi_launch"
    if precision == "NVFP4" and name == "prefill_fc1":
        return "fused"
    if precision != "BF16" and name.startswith("prefill_"):
        return "model_projection"
    return "historical_microbenchmark"


def logical_intensity(workload):
    """Count one logical read of each operand and one BF16 write."""
    m, n, k = (workload[key] for key in ("m", "n", "k"))
    elements = (m + n) * k
    precision = workload["precision"]
    if precision == "BF16":
        read_bytes = 2 * elements
    elif precision == "FP8":
        scales = 2 if workload["scale_mode"] == "fp8_tensor" else m + n
        read_bytes = elements + 4 * scales
    else:
        # K16 block scales are part of the logical inputs. Global/segment metadata,
        # storage padding and actual cache/DRAM traffic are outside this estimate.
        read_bytes = (m + n) * ((k + 1) // 2 + (k + 15) // 16)
    return 2 * m * n * k / (read_bytes + 2 * m * n)


def _fields(record, keys):
    return {key: record[key] for key in keys.split() if key in record}


def _public_source(source):
    # V1 and private inputs used ledger paths. Never publish their names.
    batch = source.get("batch")
    if batch is None:
        match = re.fullmatch(r"\d{8}T\d{6}Z_thor_l1_(study|joint|adaptive)", Path(source["file"]).parent.name)
        if match:
            batch = SOURCE_BATCHES[match[1]]
    line = source.get("line")
    if batch not in SOURCE_BATCHES.values() or type(line) is not int or line < 1:
        raise ValueError("Unrecognized Thor L1 evidence reference")
    return {"batch": batch, "line": line}


def _public_candidate(candidate):
    result = _fields(candidate, "backend implementation candidate_id stable run_replay_passed")
    result["parameters"] = _fields(candidate["parameters"],
        "algo_id cluster group raster scheduler split_k stages swizzle tile warps workspace_bytes")
    config = candidate["config"]
    result["config"] = _fields(config,
        "algo_id arch backend cluster_shape_id cta_swizzle custom_option epilogue execution_backend group "
        "heuristic_rank inner_shape_id kernel method raster reduction_scheme scale_rounding schedule "
        "scheduler split_k stages stages_id swizzle template tile tile_id tile_variant warp_specialize warps workspace")
    if "native_configuration" in config:
        result["config"]["native_configuration"] = _fields(config["native_configuration"],
            "CLUSTER_M CLUSTER_N CTA_GROUP CTA_K CTA_M CTA_N EPI_TILE L2_GROUP_SIZE MMA_K NUM_WARPS "
            "OVERLAP_EPI PIPE_DEPTH SM_COUNT TMEM_LD_SIZE TMEM_PIPE_DEPTH WB_PIPE_DEPTH "
            "ab_stages cluster cta_k cta_n l2_group_size mma_instruction mma_tile overlap_epilogue "
            "pipe_depth raster tactic wb_pipe_depth")
    if "meta" in config:
        result["config"]["meta"] = _fields(config["meta"],
            "BLOCK_SIZE_M BLOCK_SIZE_N BLOCK_SIZE_K EPILOGUE_SUBTILE GROUP_SIZE_M")
    result["launch"] = _fields(candidate["launch_metadata"], "cluster scheduler_template sm_per_mma smem stages tile workspace")
    result["timing"] = _fields(candidate["timing"], "count min_ms mean_ms p10_ms median_ms p90_ms max_ms")
    rates = candidate["throughput_tflops"]
    result["throughput_tflops"] = _fields(rates, "mean p50 max") if rates else None
    result["numeric"] = _fields(candidate["numeric"], "passed finite relative_l2 normalized_peak samples")
    if "replay" in candidate:
        replay = candidate["replay"]
        result["replay"] = {"independent": replay["independent"],
                            "evidence": [_public_source(source) for source in replay["evidence"]]}
    return result


def _public_measurement(measurement, include_comparisons):
    result = _fields(measurement, "cohort frequency_profile accepted_blocks unstable_reference_blocks")
    result["source"] = _public_source(measurement["source"])
    clocks = measurement["frequency"]
    result["frequency"] = _fields(clocks, "gpu_hz memory_hz") if clocks else None
    result["best_by_backend"] = {
        backend: {**_fields(candidate, "candidate_id implementation stable"),
                  "timing": _fields(candidate["timing"], "median_ms")}
        for backend, candidate in measurement["best_by_backend"].items()
    }
    if include_comparisons:
        result["near_optimal"] = {"cross_backend": [], "same_backend": []}
        for label, eligible in result["near_optimal"].items():
            for candidate in measurement["near_optimal"][label]:
                entry = {**_fields(candidate, "backend candidate_id"),
                         "p50_ms": candidate["timing"]["median_ms"],
                         "paired_saved_percent_median": candidate["paired_vs_selected"]["saved_percent_median"]}
                # Archived rounds have no stability gate. Only explicit failures are excluded.
                if candidate.get("stable") is False:
                    result.setdefault("excluded_unstable", []).append(entry)
                else:
                    eligible.append(entry)
    return result


def _public_rank(rank, measurements):
    result = _fields(rank, "status cohort candidate_id p50_ms absolute_latency_variable")
    result["source"] = _public_source(rank["ledger"])
    result["frequency"] = _fields(rank["frequency"], "gpu_hz memory_hz")
    measured = next(m for m in measurements if m["source"] == result["source"])
    excluded = {c["candidate_id"] for c in measured.get("excluded_unstable", [])}
    result["tied_candidate_ids"] = [cid for cid in rank["tied_candidate_ids"] if cid not in excluded]
    if result["status"] == "tied" and excluded and not result["tied_candidate_ids"]:
        result["status"] = "unstable_comparison"
    return result


def _public_workload(workload):
    result = _fields(workload, "precision phase op m n k variant accumulator scale_mode scale_layout segments contract")
    for tensor in ("activation", "weight", "output"):
        result[tensor] = _fields(workload[tensor], "layout element_stride dtype")
    return result


def selection_outcome(row, selected):
    """Describe ties separately from historical leads and single-backend coverage."""
    if selected is None:
        return "unresolved"
    if selected["near_optimal"]["cross_backend"]:
        return "cross_backend_tie"
    if selected["near_optimal"]["same_backend"]:
        return "same_backend_tie"
    if selected.get("excluded_unstable"):
        return "unstable_comparison"
    families = {"cutlass" if backend == "cutlass_evt" else backend for backend in selected["best_by_backend"]}
    if len(families) == 1:
        return "only_available_backend"
    return "stable_winner" if row["stability"] == "stable_winner" else "archived_lead"


def public_l1_lookup(lookup, score_rows):
    """Validate the score table before exporting only public fields."""
    if lookup.get("schema") != PRIVATE_L1_SCHEMA:
        raise ValueError("Expected the private final Thor L1 lookup")
    scores = {row["ID"]: row for row in score_rows}
    if len({row["id"] for row in lookup["operator_table"]}) != len(lookup["operator_table"]):
        raise ValueError("Duplicate operator ID in the L1 lookup")
    if len(scores) != len(score_rows) or set(scores) != {row["id"] for row in lookup["operator_table"]}:
        raise ValueError("The score CSV and lookup contain different operator IDs")
    table = []
    coverage = {}
    cohorts = {}
    for row in lookup["operator_table"]:
        winner = row["winner"]
        selected = row["selected_measurement"]
        scored = scores[row["id"]]
        if winner:
            timing = winner["timing"]
            rates = winner["throughput_tflops"] or {}
            metrics = {"P50 (ms)": timing["median_ms"], "Mean (ms)": timing["mean_ms"],
                       "Mean (TFLOP/s)": rates.get("mean"), "P50 (TFLOP/s)": rates.get("p50"),
                       "Max (TFLOP/s)": rates.get("max")}
            if (scored["Backend"] != winner["backend"] or scored["Implementation"] != winner["implementation"]
                    or scored["Ledger"] != selected["file"] or int(scored["Measurement line"]) != selected["line"]
                    or json.loads(scored["Parameters"]) != winner["parameters"]
                    or any((float(scored[key]) if scored[key] else None) != value for key, value in metrics.items())):
                raise ValueError(f"Score CSV disagrees with the selected measurement for {row['id']}")
        elif scored["Backend"] or scored["P50 (ms)"]:
            raise ValueError(f"Score CSV fills an unresolved operator: {row['id']}")
        result = _fields(row, "id kind precision cache scope stability selection_source reference_warning")
        result["workload"] = _public_workload(row["workload"]) if row["workload"] else None
        operator = row["operator"]
        result["operator"] = (_fields(operator, "operator op phase shape stride contract")
                              if row["kind"] == "quantization" else operator)
        if row["kind"] == "quantization":
            result["target_format"] = "NVFP4" if operator["operator"].startswith("nvfp4_") else "FP8"
        result["winner"] = _public_candidate(winner) if winner else None
        result["selected_measurement"] = _public_source(selected) if selected else None
        compared = [selected] + [rank["ledger"] for rank in row["rank_by_frequency"].values()]
        result["measurements"] = [_public_measurement(m, m["source"] in compared) for m in row["measurements"]]
        result["rank_by_frequency"] = {
            name: _public_rank(rank, result["measurements"])
            for name, rank in row["rank_by_frequency"].items()
        }
        # Preserve grouping without publishing the runtime labels used in the ledger.
        for entry in (*result["measurements"], *result["rank_by_frequency"].values()):
            if entry.get("cohort"):
                entry["cohort"] = cohorts.setdefault(entry["cohort"], f"group-{len(cohorts) + 1}")
        selection = next((m for m in result["measurements"] if m["source"] == result["selected_measurement"]), None)
        if winner and (selection is None or selection["frequency_profile"] != scored["Clock profile"]):
            raise ValueError(f"Missing or mismatched selected clock profile for {row['id']}")
        if selection:
            for backend in ("cutlass", "cutlass_evt", "cublaslt", "triton", "tvm"):
                candidate = selection["best_by_backend"].get(backend)
                expected = candidate["timing"]["median_ms"] if candidate else None
                cell = scored[f"{backend} P50 (ms)"]
                if (float(cell) if cell else None) != expected:
                    raise ValueError(f"Score CSV disagrees with {backend} P50 for {row['id']}")
        result["selection_outcome"] = selection_outcome(result, selection)
        if result["selection_outcome"] == "unstable_comparison":
            result["stability"] = "unstable_comparison"
        # Internal exceptions can contain filenames and capture details.
        result["reasons"] = []
        if not winner:
            result["reasons"].append({
                "request_scales": "B64 Down required per-request scales. Only a single alpha was captured.",
                "request_segmented": "B64 QKV required per-request segment scales. Only a shared activation scale and per-column weight scales were captured.",
            }.get((result["workload"] or {}).get("scale_mode"), "No verified selection for this operator contract."))
        precision = row["precision"] or "quantization"
        counts = coverage.setdefault(precision, {"planned": 0, "selected": 0})
        counts["planned"] += 1
        counts["selected"] += int(bool(winner))
        table.append(result)
    if coverage != lookup["coverage"]:
        raise ValueError("Published coverage differs from the final lookup")
    return {"schema": PUBLIC_L1_SCHEMA, "coverage": coverage, "operator_table": table}


def kernel_label(winner):
    config = winner["config"]
    if winner["backend"] == "cublaslt":
        return f'cuBLASLt Algo {config["algo_id"]}'
    if winner["backend"] == "cutlass_evt":
        return f'CUTLASS EVT · variant {config["tile_variant"]}'
    if winner["backend"] == "tvm":
        native = config.get("native_configuration", {})
        label = config.get("schedule", winner["implementation"])
        if "mma_instruction" in native:
            label += f' · MMA K{native["mma_instruction"][-1]}'
        if config.get("scale_rounding") == "rn":
            label += " · RN"
        return label
    return config.get("template", winner["implementation"])


def publication_points(lookup, context):
    """Build the nine representative readings per precision from the public lookup."""
    points = {}
    defaults = {
        "BF16": ("q", "o", "gate", "down"),
        "FP8": ("qkv", "o", "gate_up", "down"),
        "NVFP4": ("qkv", "o", "gate_up", "down"),
    }
    order = {name: i for i, name in enumerate(
        ("square_4096", "square_8192", "prefill_q", "prefill_qkv", "prefill_o",
         "prefill_gate", "prefill_gate_up", "prefill_down", "decode_q", "prefill_core", "decode_m1"))}
    display_projection = {"qkv": "Q", "gate_up": "Gate", "gate": "Gate", "down": "Down"}
    execution = {
        "qkv": {"zh": "QKV 合并投影（一次 GEMM）", "en": "Combined QKV projection (one GEMM)"},
        "gate_up": {"zh": "GateUp 合并投影（一次 GEMM）", "en": "Combined GateUp projection (one GEMM)"},
    }
    seen = set()
    for row in lookup["operator_table"]:
        if row["kind"] != "gemm" or row["coverage"] != "b1" or row["winner"] is None:
            continue
        w, winner = row["workload"], row.get("dashboard_measurement", row["winner"])
        precision, phase, op = (w[key] for key in ("precision", "phase", "op"))
        if (phase, op) != ("decode", "q") and (phase != "prefill" or op not in defaults[precision]):
            continue
        name = display_projection.get(op, op.upper())
        timing = winner["timing"]
        mid = row["id"]
        if mid in seen:
            raise ValueError(f"Duplicate public L1 chart ID {mid}")
        seen.add(mid)
        rates = winner["throughput_tflops"]
        point = {
            "id": mid, "name": f"{phase.title()}-{name}", "evidence_kind": "l1",
            "phase": phase, "projection": op, "scale_mode": w["scale_mode"], "contract": w["contract"],
            "shape": "×".join(str(w[k]) for k in ("m", "n", "k")),
            "m": w["m"], "n": w["n"], "k": w["k"], "variant": w["variant"],
            "activation_stride": w["activation"]["element_stride"],
            "ai": logical_intensity(w), "tflops": rates["mean"], "p50_tflops": rates["p50"], "max_tflops": rates["max"],
            "p50_ms": timing.get("sample_median_ms", timing["median_ms"]), "samples": timing["count"],
            "backend": winner["backend"],
            "kernel": winner.get("kernel") or kernel_label(winner), "parameters": winner["parameters"],
            "frequency_profile": winner["measurement"].get("frequency_profile"),
            "frequency": winner["measurement"].get("frequency"),
            "cache": row["cache"], "scope": row["scope"],
            "source": "{batch}#{line}".format(**winner["source"]),
        }
        if op in execution:
            point["actual_operator"] = execution[op]
        points.setdefault(precision, []).append(point)
    for item in lookup["context_points"]:
        precision = item["precision"]
        point = {key: value for key, value in item.items() if key not in ("precision", "sample_count")}
        point["samples"] = item["sample_count"]
        if item["evidence_kind"] == "calibration":
            point["ai"] = logical_intensity(item)
            point["scope"] = "prepacked_gemm_only"
        elif item["evidence_kind"] == "model_core":
            # The historical lookup omits AI. A raw GEMM report has different output traffic.
            prior = context[item["id"]]
            if prior.get("scope") == "in_model_raw_gemm_sum":
                legacy_ai = {"BF16": (1110.4, 1.0), "FP8": (1919.5, 2.0), "NVFP4": (2637.2, 3.55)}
                point["ai"] = legacy_ai[precision][0 if item["phase"] == "prefill" else 1]
            else:
                point["ai"] = prior["ai"]
            steps = 1 if item["phase"] == "prefill" else 32
            point["boundary"] = {
                "zh": f"模型内 Linear Core CUDA Event 累计，{steps} 步，含调用内融合，独立 pack 和 producer 单列",
                "en": f"In-model Linear Core CUDA Event sum over {steps} step(s), including in-call fusion. Standalone pack and producers timed separately.",
            }
        else:
            raise ValueError(f"Unknown Thor context point {item['id']}")
        points[precision].append(point)

    def sort_points(precision, point):
        if point["evidence_kind"] == "l1":
            name = f"{point['phase']}_{point['projection']}"
        else:
            name = point["id"].removeprefix(precision.lower() + "_")
        return order[name]

    for precision in defaults:
        rows = points.get(precision, [])
        positions = [sort_points(precision, point) for point in rows]
        if len(rows) != 9 or len(set(positions)) != 9:
            raise ValueError(f"Expected nine distinct Thor readings for {precision}")
        rows.sort(key=lambda point: sort_points(precision, point))
    return points


def with_l1_publication(report, lookup):
    devices = report.get("devices", [report])
    thors = [d for d in devices if d.get("hardware", {}).get("id") == "nvidia-thor"]
    if len(thors) != 1:
        raise ValueError("Expected exactly one NVIDIA Thor report")
    thor = thors[0]
    old = {row["id"]: row for rows in thor["operators"].values() for row in rows if row.get("evidence_kind") != "l1"}
    thor["operators"] = publication_points(lookup, old)
    thor.pop("measurement", None)
    thor["display"] = {"theoretical_only": True,
                       "title": {"zh": "硬件性能分析", "en": "Hardware performance"}}
    official = thor["ceilings"]["official"]
    official["source"] = "https://developer.nvidia.com/blog/introducing-nvidia-jetson-thor-the-ultimate-platform-for-physical-ai/"
    official["precisions"]["BF16"]["peak_kind"] = "derived_reference"
    official["precisions"]["BF16"]["peak_basis"] = "1035 TFLOP/s NVFP4 ÷ 4"
    return report


def with_l1_selection(base, lookup):
    """Project chart fields from the final or public Thor L1 lookup."""
    if lookup.get("schema") == "thor-l1-public-v3":
        return with_l1_publication(base, lookup)
    if lookup.get("schema") not in (PRIVATE_L1_SCHEMA, "thor-l1-public-v1", PUBLIC_L1_SCHEMA):
        raise ValueError("Expected the final Thor L1 lookup schema")
    reports = base.get("devices", [base])
    thor = [report for report in reports if report.get("hardware", {}).get("id") == "nvidia-thor"]
    if len(thor) != 1:
        raise ValueError("Expected exactly one NVIDIA Thor report")
    thor[0].pop("measurement", None)
    operators = thor[0]["operators"]
    for precision in ("BF16", "FP8", "NVFP4"):
        old = [point for point in operators[precision] if point.get("evidence_kind") != "l1"]
        operators[precision] = [{**point, "evidence_kind": thor_evidence_kind(precision, point["id"])}
                                for point in old]
    for row in lookup["operator_table"]:
        winner = row["winner"]
        if row["kind"] != "gemm" or winner is None:
            continue
        w = row["workload"]
        precision = w["precision"]
        source = row["selected_measurement"]
        measured = next(m for m in row["measurements"] if m["source"] == source)
        reference = _public_source(source)
        outcome = row.get("selection_outcome")
        if lookup["schema"] == PRIVATE_L1_SCHEMA:
            outcome = selection_outcome(row, _public_measurement(measured, True))
        rates = winner["throughput_tflops"]
        p50_ms = winner["timing"]["median_ms"]
        phase = w["phase"]
        op = w["op"]
        name = {"gate_up": "Gate/Up", "head": "Head"}.get(op, op.upper())
        operators[precision].append({
            "id": row["id"], "name": f"{phase.title()}-{name}", "evidence_kind": "l1",
            "phase": phase, "projection": op, "scale_mode": w["scale_mode"],
            "shape": "×".join(str(w[key]) for key in ("m", "n", "k")), "m": w["m"], "n": w["n"], "k": w["k"],
            "activation_stride": w["activation"]["element_stride"],
            "variant": w.get("variant", row["id"].rsplit("/", 1)[-1]),
            "ai": logical_intensity(w), "tflops": rates["mean"],
            "p50_tflops": rates["p50"], "max_tflops": rates["max"], "p50_ms": p50_ms,
            "backend": winner["backend"], "implementation": winner["implementation"],
            "kernel": kernel_label(winner),
            "parameters": {key: value for key,value in winner["parameters"].items() if value is not None},
            "frequency_profile": measured["frequency_profile"], "frequency": measured["frequency"],
            "selection_outcome": outcome,
            "stability": "unstable_comparison" if outcome == "unstable_comparison" else row["stability"],
            "reference_warning": row["reference_warning"],
            "cache": row["cache"], "scope": row["scope"],
            "source": f'{reference["batch"]}#{reference["line"]}',
        })
    return base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_arguments(parser)
    parser.add_argument("--l1-lookup", type=Path, help="Import the final Thor L1 selections")
    parser.add_argument("--l1-csv", type=Path, help="Verify the final operator score CSV when exporting a public lookup")
    parser.add_argument("--public-l1", action="store_true", help="Export the public Thor L1 lookup")
    parser.add_argument("--base-report", type=Path, help="Existing report with calibrated ceilings and context points")
    parser.add_argument("-o", "--output", type=Path, help="Optional output JSON path (defaults to stdout)")
    args = parser.parse_args()
    try:
        if args.public_l1:
            if args.l1_lookup is None or args.l1_csv is None:
                parser.error("--public-l1 requires --l1-lookup and --l1-csv")
            with args.l1_csv.open(encoding="utf-8-sig", newline="") as stream:
                report = public_l1_lookup(json.loads(args.l1_lookup.read_text(encoding="utf-8")),
                                          list(csv.DictReader(stream)))
            # References are run IDs and line numbers. Reject private paths even if an
            # upstream free-text field was populated with one.
            compact = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            if re.search(r'(?:^|[\s"\'])[/~][^\s"\']+|[A-Za-z]:\\\\|(?:file|ssh)://', compact):
                raise ValueError("Private path or URI in the public Thor L1 lookup")
        elif args.l1_lookup:
            if args.base_report is None:
                parser.error("--l1-lookup requires the existing --base-report")
            report = with_l1_selection(json.loads(args.base_report.read_text(encoding="utf-8")),
                                       json.loads(args.l1_lookup.read_text(encoding="utf-8")))
        elif any((args.mma_run, args.roofline_run, args.aligned_run, args.dispatch_run)):
            report = build_report(args.mma_run, args.roofline_run, args.aligned_run, args.dispatch_run)
        else:
            report = json.loads((args.base_report or DATA_DIR / "roofline.json").read_text(encoding="utf-8"))
        payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        if args.output:
            args.output.write_text(payload, encoding="utf-8")
        else:
            sys.stdout.write(payload)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(1, f"Cannot build roofline report: {error}\n")


if __name__ == "__main__":
    main()
