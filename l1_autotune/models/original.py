"""Unranked capture controls. Only activation steps can also be fixed ATen operators."""
from dataclasses import replace

from ..backends import Candidate, Unsupported
from ..contracts import RAW, physical
from .quantization import bind_step, partition, untile


def requirements(precision):
    if precision == "BF16":
        return dict(method="torch.nn.functional.linear", missing=[])
    if precision == "INT4":
        return dict(method="decoded_mm", missing=[])
    return dict(method="first valid cuBLASLt Heuristic or decoded_mm", missing=[])


def prepare(op, args, ctx):
    if op["family"] != "matrix":
        rows, used = partition(op)
        return Candidate("model", "baseline", dict(method=op["family"], rows=rows), workspace=used)
    p = op["precision"]
    if p == "BF16":
        return Candidate("model", "baseline", dict(method="torch.nn.functional.linear"))
    if p != "INT4":
        from ..backends import cublaslt
        native = physical(op)
        native.pop("allow_fp8_fast_accum", None)
        try:
            proposal = next(cublaslt.tune(native, args, ctx), None)
            if proposal:
                return replace(proposal, source="baseline")
        except (Unsupported, OSError, RuntimeError) as exc:
            ctx.record("model_control", reason=str(exc)[:500])
    # Only for generating deterministic real activations. No nomination or replay search.
    ctx.record("model_control", method="decoded_mm", precision=p)
    return Candidate("model", "baseline", dict(method="decoded_mm"))


def _decoded_mm(op):
    import torch
    p, k = op["precision"], op["k"]
    if p == "NVFP4":
        levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device="cuda")

    def decode(x, scale=None):
        if p == "INT8":
            return x.double()
        if p == "FP8":
            return x.float()
        bits = torch.stack((x & 15, x >> 4), -1).flatten(1)
        if p == "INT4":
            # Every partial sum is exact in FP32 up to this absolute sum bound.
            dtype = torch.float32 if k * 8**2 <= 2**24 else torch.float64
            return (bits.to(torch.int16) ^ 8).sub_(8).to(dtype)
        values = levels[(bits & 7).long()] * torch.where(bits >= 8, -1., 1.)
        sf = untile(scale, len(x), k).float().unsqueeze(-1)
        return (values.view(len(x), -1, 16) * sf).flatten(1)

    def run(a, w, *scales):
        sa, sw = scales or (None, None)
        return torch.mm(decode(a, sa), decode(w, sw).T).to(getattr(torch, RAW[p]))
    return run


def load(op, candidate, ctx):
    import torch
    if op["family"] != "matrix":
        return bind_step(op, candidate.config["rows"])
    if candidate.config["method"] == "decoded_mm":
        return _decoded_mm(op)
    return torch.nn.functional.linear
