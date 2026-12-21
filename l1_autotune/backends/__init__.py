"""Only the backend knows its official tuner. Import GPU dependencies lazily."""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

NAMES = ("cutlass", "cublaslt", "triton", "cutlass_evt")


class Unsupported(Exception):
    """No applicable native path for this contract."""


@dataclass
class Context:
    root: Path  # run directory. Files in candidates use relative paths.
    device: dict  # cc (int, e.g. 87), sms, warp, threads, smem_static, smem_optin, l2, name, uuid
    options: dict  # per-tool config, e.g. trials, timeout_s
    record: Callable  # ctx.record(event: str, **details) JSON serializable
    probed: dict = None  # frozen capability report for a discovery worker


@dataclass
class Candidate:
    backend: str  # see NAMES
    source: str  # provenance is separate from the executable descriptor
    config: dict  # JSON serializable
    files: tuple = ()  # tuple[str, ...] relative to ctx.root
    workspace: int = 0  # algorithm scratch space, excluding the output
    profiler_ms: float = None  # discovery evidence, never part of the executable


# OPTIONS maps public search fields to CPU-only validators. The shared policy
# handles family and precision scope. Internal diagnostics never enter OPTIONS.
# Module functions:
# probe(device: dict, options: dict) -> dict with available:bool [reason,version,...]
# tune(op: dict, args: tuple, ctx: Context) -> iterable[Candidate]
# load(op: dict, candidate: Candidate, ctx: Context) -> callable(*args) -> output Tensor
# load never searches or compiles. Use the current CUDA device.
# op: family, precision (BF16 INT8 INT4 FP8 NVFP4), m,n,k, phase, workspace (available bytes).
# matrix args: (A[M,K], W[N,K]) contiguous. INT4 K/2 uint8 low-first. FP8 E4M3FN.
# Fused EVT receives A, W and both scale vectors and returns the final BF16 matrix.
# NVFP4: (packed_A, packed_W, A_block_scales, W_block_scales) K16 tiled UE4M3.
# Return raw [M,N] tensor: BF16 -> bf16 (fp32 accumulation), INT* -> int32,
# FP8/NVFP4 -> fp32. The model applies external scales outside the GEMM.
# Non-matrix args and expected output described in the per-family contracts.


def check_route(op, name, source, cfg, options):
    """Check the frozen contract and provenance independently of performance."""
    if cfg.get("fast_accum") and options.get("fast_accum") == "off":
        raise ValueError("FastAccum disabled for this tool")
    if cfg.get("fast_accum") and not (op["precision"] == "FP8" and op.get("allow_fp8_fast_accum")):
        raise ValueError("FastAccum not authorized by the FP8 contract")
    if name == "triton":
        constants = cfg.get("constants", {})
        expanded = options.get("expand_configs") and (
            constants.get("GROUP_M", 8) != 8 or constants.get("SPLIT_K", 1) > 1)
        expected = "official_template" if expanded else "upstream"
        if source != (expected if op["family"] == "matrix" else "project_template"):
            raise ValueError("Triton expansion not authorized")
        return
    if name == "cublaslt" and source == "capability_enumeration":
        if not options.get("custom_find"):
            raise ValueError("CustomFind not authorized")
        source = "upstream"  # Same token ABI and numerical contract.
    extended = name == "cutlass_evt" or (name == "cutlass" and cfg.get("schedule_variant"))
    if source != ("official_template" if extended else "upstream") or cfg.get("level") != (
            "P1" if extended else "P0"):
        raise ValueError("unexpected implementation source")
    if cfg.get("schedule_variant") and not options.get("schedule_extensions"):
        raise ValueError("schedule variant not authorized")
    if name == "cutlass_evt" and not cfg.get("stream_k") and cfg["split"] != 1:
        raise ValueError("ordinary visitor does not support Split-K")
    if name == "cutlass" and bool(cfg.get("fast_accum")) != ("fastaccum" in cfg["kernel"].lower()):
        raise ValueError("CUTLASS accumulation mode mismatch")
