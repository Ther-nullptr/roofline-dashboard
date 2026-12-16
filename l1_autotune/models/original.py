"""Untuned Llama model operations. These are always reported as controls."""
import ctypes as C
from dataclasses import replace
import os
import shutil

from ..backends import Candidate, Unsupported
from ..backends.host import I, P, U, build, cutlass, function, stream
from ..contracts import blocks, physical
from .quantization import bind_step, partition


def requirements(precision):
    """Preflight the real forward separately from the set of search tools."""
    if precision == "BF16":
        return dict(method="torch.nn.functional.linear", missing=[])
    if precision.startswith("INT"):
        missing = []
        if not shutil.which(os.getenv("NVCC", "nvcc")):
            missing.append("nvcc")
        try:
            cutlass()
        except Unsupported as exc:
            missing.append(str(exc))
        return dict(method="original_evt", missing=missing, requires="target integer instructions")
    from ..backends import cublaslt
    lt = cublaslt.probe(None, {})
    return dict(method="first valid cuBLASLt Heuristic", requires="actual recommendation on each matrix",
                missing=[] if lt["available"] else [lt["reason"]])


def _evt(op, path):
    import torch
    m, n, k = (op[key] for key in ("m", "n", "k"))
    fn = function(C.CDLL(str(path)), "integer_evt", *([I]*7), P, P, P, P, U, P, P, I, I, P, P)

    def invoke(args, scratch=None):
        x, w, sa, sw = args
        out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
        used = U()
        cap = op["workspace"] if scratch is None else scratch.numel()
        rc = fn(m, n, k, k, k, n, 1, x.data_ptr(), w.data_ptr(), out.data_ptr(),
                None if scratch is None else scratch.data_ptr(), cap, C.byref(used), stream(),
                int(scratch is not None), -1, sa.data_ptr(), sw.data_ptr())
        if rc:
            raise Unsupported(f"integer model EVT status {rc}")
        return used.value if scratch is None else out
    return invoke


def prepare(op, args, ctx):
    p = op["precision"]
    if op["family"] != "matrix":
        rows, used = partition(op)
        return Candidate("model", "baseline", dict(method=op["family"], rows=rows), workspace=used)
    if p == "BF16":
        return Candidate("model", "baseline", dict(method="torch.nn.functional.linear"))
    if p.startswith("INT"):
        # The single original row/channel EVT, never a candidate generator.
        params = dict(TYPE_ID=1 if p == "INT8" else 2, BM=64, BN=64,
                      BK=64 if p == "INT8" else 128, STAGES=3, SCALAR=0)
        root = cutlass()
        flags = ["--expt-relaxed-constexpr", "-I" + str(root / "include"),
                 "-I" + str(root / "tools/util/include"), *[f"-D{k}={v}" for k, v in params.items()]]
        relative = build(ctx, "original_evt.cu", flags, cuda=True)
        used = _evt(op, ctx.root / relative)(args)
        return Candidate("model", "baseline", dict(method="original_evt", params=params), (relative,), used)
    # A separate default recommendation for the unoptimized prepacked forward.
    # Persist it *before* collecting replay inputs. No search during replay.
    from ..backends import cublaslt
    native = physical(op)
    proposal = next(cublaslt.tune(native, next(blocks(native, args)), ctx), None)
    if proposal is None:
        raise Unsupported(f"no cuBLASLt recommendation for {p} model forward")
    return replace(proposal, source="baseline")


def load(op, candidate, ctx):
    import torch
    if op["family"] != "matrix":
        return bind_step(op, candidate.config["rows"])
    if candidate.config["method"] == "original_evt":
        invoke = _evt(op, ctx.root / candidate.files[0])
        scratch = torch.empty(candidate.workspace, dtype=torch.uint8, device="cuda")
        return lambda *args: invoke(args, scratch)
    return torch.nn.functional.linear
