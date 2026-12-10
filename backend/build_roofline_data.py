"""Build streamlined Thor Roofline JSON for NVFP4 and FP8 with switchable ceilings.

Uses Python standard-library modules only. Aligns:
- Measured sustained 20-SM ceilings (20261204T034945Z_mma_20sm): NVFP4 747.3T, FP8 297.0T, BW 251.66 GB/s
- Official Thor datasheet ceilings: NVFP4 1035.0T, FP8 517.0T, BW 273.0 GB/s
- Latest verified single-operator and model Linear Core measurements:
  * NVFP4: 20261206T084617Z_thor_pinned_alignment (QKV/O/FC1/Down/Linear Core),
           20261207T162924Z_nvfp4_dispatch (8192^3), 20261203T065610Z_roofline (Decode M=1)
  * FP8:   20261203T065610Z_roofline (comparison.csv & results.jsonl)
"""

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys


DEFAULT_MMA_RUN = Path("/Users/yunyi/Downloads/qagent/runs/20261204T034945Z_mma_20sm")
DEFAULT_ROOFLINE_RUN = Path("/Users/yunyi/Downloads/qagent/runs/20261203T065610Z_roofline")
DEFAULT_ALIGNED_RUN = Path("/Users/yunyi/Downloads/qagent/runs/20261206T084617Z_thor_pinned_alignment")
DEFAULT_DISPATCH_RUN = Path("/Users/yunyi/Downloads/qagent/runs/20261207T162924Z_nvfp4_dispatch")

WEIGHT_BYTES = {"BF16": 2.0, "FP8": 1.0, "NVFP4": 0.5}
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


def build_report(mma_run: Path, roofline_run: Path, aligned_run: Path, dispatch_run: Path = DEFAULT_DISPATCH_RUN):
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
            "source": "20261202T152618Z_mixed_full",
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
            "source": aligned_run.name,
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
            "source": aligned_run.name,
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
            "source": aligned_run.name,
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
            "source": aligned_run.name,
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
            "source": aligned_run.name,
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
            "source": dispatch_run.name,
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
            "source": "20261207T143001Z_nvfp4_square_swizzle",
        },
    ]

    # FP8 points (from 20261203T065610Z_roofline comparison.csv & compute results)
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
            "source": "20261202T152618Z_mixed_full",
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
            "source": roofline_run.name,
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
            "source": "20261128T054944Z_llama3_63case",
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
            "source": "20261128T054944Z_llama3_63case",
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
            "source": "20261202T152618Z_mixed_full",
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
            "source": "20261128T054944Z_llama3_63case",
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
            "source": "20261128T054944Z_llama3_63case",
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
            "source": roofline_run.name,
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
            "source": "20261202T152618Z_mixed_full",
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
            "source": roofline_run.name,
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
            "source": "20261128T054944Z_llama3_63case",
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
            "source": "20261128T054944Z_llama3_63case",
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
            "source": "20261202T152618Z_mixed_full",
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
            "source": "20261128T054944Z_llama3_63case",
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
            "source": "20261128T054944Z_llama3_63case",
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
            "source": roofline_run.name,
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
    parser.add_argument("--mma-run", type=Path, default=DEFAULT_MMA_RUN, help="20-SM steady MMA run directory")
    parser.add_argument("--roofline-run", type=Path, default=DEFAULT_ROOFLINE_RUN, help="Calibrated roofline run directory")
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
