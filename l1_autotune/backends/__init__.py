"""Only the backend knows its official tuner. Import GPU dependencies lazily."""
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

NAMES = ("cutlass", "cublaslt", "triton")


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
    source: str  # "upstream" or "project_template" or "baseline"
    config: dict  # JSON serializable
    files: tuple = ()  # tuple[str, ...] relative to ctx.root
    workspace: int = 0  # extra bytes beyond the shared staging output


# OPTIONS maps public search fields to CPU-only validators. The shared policy
# handles family and precision scope. Internal diagnostics never enter OPTIONS.
# Module functions:
# probe(device: dict, options: dict) -> dict with available:bool [reason,version,...]
# tune(op: dict, args: tuple, ctx: Context) -> iterable[Candidate]
# load(op: dict, candidate: Candidate, ctx: Context) -> callable(*args) -> output Tensor
# load never searches or compiles. No design-specific device names. Use cuda:0.
# op: family, precision (BF16 INT8 INT4 FP8 NVFP4), m,n,k, phase, workspace (available bytes).
# matrix args: (A[M,K], W[N,K]) contiguous. INT4 K/2 uint8 low-first. FP8 E4M3FN.
# NVFP4: (packed_A, packed_W, A_block_scales, W_block_scales) K16 tiled UE4M3.
# Return raw [M,N] tensor: BF16 -> bf16 (fp32 accumulation), INT* -> int32,
# FP8/NVFP4 -> fp32. Core applies scales, handles row blocking, counts staging.
# Non-matrix args and expected output described in the per-family contracts.
