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


def _evt(op, path, sms):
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
                int(scratch is not None), sms, sa.data_ptr(), sw.data_ptr())
        if rc:
            raise Unsupported(f"integer model EVT status {rc}")
        return used.value if scratch is None else out
    return invoke


def prepare(op, args, ctx):
    # Resolve the capture control once. Frozen execution never retries or changes it.
    try:
        return _preferred(op, args, ctx)
    except (Unsupported, OSError, RuntimeError) as exc:
        if op["family"] != "matrix" or op["precision"] == "BF16":
            raise
        m, n, k = op["m"], op["n"], op["k"]
        # Bound the temporary decoded operand pair and dot/scaling buffers.
        block = min(max(m, n), k)
        while block and (min(m, block) + min(n, block)) * k * 32 + block * block * 16 > op["workspace"]:
            block //= 2
        if not block:
            raise Unsupported("decoded model control exceeds workspace") from exc
        cap = (min(m, block) + min(n, block)) * k * 32 + block * block * 16
        ctx.record("model_control", method="decoded_mm", reason=str(exc)[:500])
        return Candidate("model", "baseline", dict(method="decoded_mm", block=block), workspace=cap)


def _preferred(op, args, ctx):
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
        used = _evt(op, ctx.root / relative, ctx.device["sms"])(args)
        return Candidate("model", "baseline", dict(method="original_evt", params=params), (relative,), used)
    # A separate default recommendation for the unoptimized prepacked forward.
    # Persist it *before* collecting replay inputs. No search during replay.
    from ..backends import cublaslt
    # Keep the ordinary first Lt recommendation as the same control in both policies.
    native = physical(op)
    native.pop("allow_fp8_fast_accum", None)
    proposal = next(cublaslt.tune(native, next(blocks(native, args)), ctx), None)
    if proposal is None:
        raise Unsupported(f"no cuBLASLt recommendation for {p} model forward")
    return replace(proposal, source="baseline")


def _decoded_mm(op, block):
    """Capture-only Torch control on the same packed codes. Never a deployment candidate."""
    import torch
    from .quantization import untile
    p = op["precision"]
    if p == "NVFP4":
        # E2M1 levels for the packed four-bit input.
        levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device="cuda")

    def decode(x, sf, sl):
        part = x[sl]
        if p == "INT8":
            return part.double()
        if p == "FP8":
            return part.float()
        bits = torch.stack((part & 15, part >> 4), -1).flatten(1)
        if p == "INT4":
            return (bits.to(torch.int16) ^ 8).sub_(8).double()
        values = levels[(bits & 7).long()] * torch.where(bits >= 8, -1., 1.)
        return (values.view(len(part), -1, 16) * sf[sl].float().unsqueeze(-1)).flatten(1)

    def run(a, w, sa, sw, *scales):
        m, n, k = op["m"], op["n"], op["k"]
        out = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
        ax, wx = (untile(scales[0], m, k), untile(scales[1], n, k)) if scales else (None, None)
        for i in range(0, m, block):
            r = slice(i, i + block)
            lhs = decode(a, ax, r)
            for j in range(0, n, block):
                c = slice(j, j + block)
                dot = torch.mm(lhs, decode(w, wx, c).T).float()
                dot.mul_(sa if scales else sa[r, None]).mul_(sw if scales else sw[None, c])
                out[r, c].copy_(dot)
                del dot
        return out
    return run


def load(op, candidate, ctx):
    import torch
    if op["family"] != "matrix":
        return bind_step(op, candidate.config["rows"])
    if candidate.config["method"] == "decoded_mm":
        return _decoded_mm(op, candidate.config["block"])
    if candidate.config["method"] == "original_evt":
        invoke = _evt(op, ctx.root / candidate.files[0], ctx.device["sms"])
        scratch = torch.empty(candidate.workspace, dtype=torch.uint8, device="cuda")
        return lambda *args: invoke(args, scratch)
    return torch.nn.functional.linear
