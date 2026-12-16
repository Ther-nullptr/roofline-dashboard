"""Separate references. Integer dot products are evaluated in INT64 on the CPU."""
import math
import random

from ..contracts import output_spec


def check_evidence(op, inputs, numeric, backend, policy):
    """Check Reference.check receipts without loading CUDA or model weights."""
    if not inputs or not isinstance(numeric, dict) or numeric.keys() != inputs.keys():
        raise ValueError("numeric evidence does not cover the captured samples")
    if op["family"] != "matrix":
        shape, dtype = output_spec(op)
        size = math.prod(shape) * (4 if dtype == "float32" else 1)
        if any(not isinstance(item, dict) or type(item.get("exact_bytes")) is not int or
               item["exact_bytes"] != size for item in numeric.values()):
            raise ValueError("incomplete quantization byte check")
        return

    points = min(policy["points"], op["m"] * op["n"])
    integer = op["precision"].startswith("INT")
    # The fused model EVT does not expose its accumulator. Staged tools do.
    checked = points if integer and backend != "model" else 0
    for item in numeric.values():
        if (not isinstance(item, dict) or type(item.get("points")) is not int or item["points"] != points
                or type(item.get("int32_checked")) is not int or item["int32_checked"] != checked):
            raise ValueError("incomplete matrix or INT32 checks")
        for field in ("relative_l2", "peak"):
            value = item.get(field)
            if type(value) not in (int, float) or not 0 <= value <= (0 if integer else policy[field]):
                raise ValueError(f"invalid matrix {field} evidence")


def positions(m, n, count):
    rng = random.Random(20261212)
    size = min(count, m * n)
    corners = [(0, 0), (m-1, n-1), (m-1, 0), (0, n-1), (m//2, n//2)]
    points = set(corners[:size])
    while len(points) < size:
        points.add(divmod(rng.randrange(m*n), n))
    return sorted(points)


def _block_indices(rows, k):
    import torch
    # Independent address formula: K16 block, 4 adjacent blocks per 128-row tile.
    r = rows[:, None]
    b = torch.arange(k // 16, device=r.device)[None, :]
    return ((r // 128 * math.ceil(k / 64) + b // 4) * 512
            + r % 32 * 16 + (r // 32) % 4 * 4 + b % 4)


def _decode(x, p, indices, k, tiles):
    import torch
    if p == "FP8":
        return x.view(torch.uint8)[indices].cpu().view(x.dtype).double()
    selected = x[indices].cpu()
    if p == "BF16":
        return selected.double()
    if p == "INT8":
        return selected.long()
    digits = torch.stack((selected % 16, selected // 16), dim=2).flatten(1).long()
    if p == "INT4":
        return (digits ^ 8) - 8
    magnitudes = torch.tensor([0., 0.5, 1., 1.5, 2., 3., 4., 6.], dtype=torch.float64)
    value = magnitudes[digits % 8] * (1 - 2 * (digits // 8))
    scales = tiles[_block_indices(indices, k)].cpu().view(torch.float8_e4m3fn)
    return value * scales.double().repeat_interleave(16, 1)


def _quantization(op, args):
    import torch
    x = args[0]
    kind, m, k = op["family"], op["m"], op["k"]
    limit = 127 if op["precision"] == "INT8" else 7

    def norm(t, dim):
        lo, hi = torch.aminmax(t, dim=dim)
        return torch.maximum(-lo, hi)

    if kind == "amax":
        return norm(x, 1)
    if kind == "scale":
        return torch.where(x > 0, x * (1.0 / limit), torch.ones_like(x))
    if kind == "quantize":
        y = x * torch.ones_like(args[1]).div(args[1])[:, None]
        base = y.floor()
        frac = y - base
        up = (frac > 0.5) | ((frac == 0.5) & (base.remainder(2) == 1))
        return (base + up).clamp(-limit, limit).to(torch.int8)
    if kind == "pack":
        pairs = x.view(m, -1, 2).long().remainder(16)
        return (pairs[:, :, 1] * 16 + pairs[:, :, 0]).byte()
    if kind == "fp8_scale":
        return norm(x, 1).clamp_min(1e-12) * (1.0 / 448)
    if kind == "fp8_encode":
        return torch.div(x, args[1].view(-1, 1)).clip(-448, 448).to(torch.float8_e4m3fn)
    if kind == "global_scale":
        return norm(x.flatten(), 0).clamp_min(1e-12).reshape(1) * (1.0 / 2688)
    index = _block_indices(torch.arange(m, device=x.device), k)
    if kind == "block_scale":
        blocks = norm(x.view(m, -1, 16), 2) / (args[1] * 6)
        layout = torch.zeros(output_spec(op)[0], dtype=torch.uint8, device=x.device)
        layout[index] = blocks.clip(0, 448).to(torch.float8_e4m3fn).view(torch.uint8)
        return layout
    if kind == "nvfp4_pack":
        scale = args[2][index].view(torch.float8_e4m3fn).float() * args[1]
        value = x.view(m, -1, 16) / scale.masked_fill(scale == 0, 1).unsqueeze(-1)
        absolute = value.abs()
        codes = torch.signbit(value).byte() * 8
        # Alternating open and closed intervals implement E2M1 ties-to-even.
        for i, edge in enumerate((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.)):
            codes.add_(absolute >= edge if i % 2 else absolute > edge)
        pairs = codes.view(m, -1, 2)
        return pairs[:, :, 0] + 16 * pairs[:, :, 1]
    raise ValueError(kind)


class Reference:
    def __init__(self, op, args, policy):
        import torch
        self.op, self.policy = op, policy
        if op["family"] != "matrix":
            self.expected = _quantization(op, args)
            return
        p, k = op["precision"], op["k"]
        points = positions(op["m"], op["n"], policy["points"])
        self.row, self.col = (torch.tensor(v) for v in zip(*points))
        a = _decode(args[0], p, self.row, k, args[4] if p == "NVFP4" else None)
        w = _decode(args[1], p, self.col, k, args[5] if p == "NVFP4" else None)
        self.dot = (a * w).sum(1)
        values = self.dot.float()
        if p != "BF16":
            sa, sw = args[2].cpu(), args[3].cpu()
            if p != "NVFP4":
                sa, sw = sa[self.row], sw[self.col]
            values = values * sa * sw
        self.expected = values.bfloat16()

    def check(self, binding, args):
        import torch
        checked = 0
        integer = self.op["precision"].startswith("INT")

        def observe(start, end, raw):
            nonlocal checked
            mask = (self.row >= start) & (self.row < end)
            got = raw[self.row[mask]-start, self.col[mask]].cpu()
            if got.dtype != torch.int32 or not torch.equal(got.long(), self.dot[mask]):
                raise ValueError("incorrect INT32 partial result")
            checked += got.numel()

        out = binding.run(args, observe if integer else None)
        if integer and binding.staged and checked != len(self.row):
            raise ValueError("incomplete INT32 coverage")
        return self.output(out, checked)

    def output(self, out, checked=0):
        import torch
        integer = self.op["precision"].startswith("INT")
        shape, dtype = output_spec(self.op)
        if out.shape != shape or out.dtype != getattr(torch, dtype) or not out.is_contiguous():
            raise ValueError("output layout or dtype differs")
        if self.op["family"] != "matrix":
            if not torch.equal(out.view(torch.uint8), self.expected.view(torch.uint8)):
                raise ValueError("quantization bytes differ")
            return dict(exact_bytes=out.numel() * out.element_size())
        if not torch.isfinite(out).all().item():
            raise ValueError("non-finite matrix output")
        actual = out[self.row, self.col].cpu()
        if integer and not torch.equal(actual, self.expected):
            raise ValueError("incorrect integer rescaling")
        ref = self.expected.double()
        delta = actual.double() - ref
        l2 = float(delta.norm()) / max(float(ref.norm()), 1e-30)
        peak = float(delta.abs().max()) / max(float(ref.abs().max()), 1e-30)
        if not (l2 <= self.policy["relative_l2"] and peak <= self.policy["peak"]):
            raise ValueError(f"matrix error L2={l2:g} peak={peak:g}")
        return dict(points=len(ref), int32_checked=checked, relative_l2=l2, peak=peak)
