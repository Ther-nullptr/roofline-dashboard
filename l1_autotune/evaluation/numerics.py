"""Separate references. Integer dot products are evaluated in INT64 on the CPU."""
import math
import random

from ..contracts import digest, output_spec


def accuracy_scope(policy):
    """Describe what Strict and Loose measure at the L1 GEMM boundary."""
    return dict(implementation_error=dict(reference="same_encoded_operands", unit="ratio",
                                          max_points_per_check=policy["points"],
                                          aggregation="max_over_calls_and_representative"),
                quantization_loss=dict(status="not_evaluated", stage="model_integration"))


def implementation_error(checks):
    """Include the representative sample used in both eligibility checks."""
    scores = checks + [c["representative"] for c in checks if "representative" in c]
    return dict(max_relative_l2=max(s["relative_l2"] for s in scores),
                max_peak=max(s["peak"] for s in scores))


def strict_policy(policy, precision=None):
    if precision == "BF16" and "bf16_strict_relative_l2" in policy:
        return dict(policy, relative_l2=policy["bf16_strict_relative_l2"], peak=policy["bf16_strict_peak"])
    if "strict_relative_l2" in policy:
        return dict(policy, relative_l2=policy["strict_relative_l2"], peak=policy["strict_peak"])
    # Legacy records registered only FP8 thresholds.
    return dict(policy, relative_l2=policy["fp8_strict_l2"], peak=policy["fp8_strict_peak"])


def passes(score, limits):
    return (score["relative_l2"] <= limits["relative_l2"] and score["peak"] <= limits["peak"]
            and ("representative" not in score or passes(score["representative"], limits)))


def eligible_ids(checks, calls, limits):
    """All matrix finalists with complete passing evidence, regardless of nomination."""
    return {uid for uid, scores in checks.items()
            if scores and len(scores) == len(calls) and all(passes(s, limits) for s in scores)}


def error_contract(op, policy):
    """Describe implementation error against identical encoded operands."""
    if op["family"] != "matrix":
        return dict(level="N0", output="exact_bytes")
    integer = op["precision"].startswith("INT")
    if op.get("boundary") == "raw_gemm":
        return dict(level="N0" if integer else "N1", output=output_spec(op)[1],
                    accumulator=op["accumulator"], relative_l2=0 if integer else policy["relative_l2"],
                    peak=0 if integer else policy["peak"])
    return dict(level="N0" if integer else "N1", output="exact_bf16" if integer else "bounded_bf16",
                accumulator="exact_int32_when_exposed" if integer else "fp32",
                relative_l2=0 if integer else policy["relative_l2"], peak=0 if integer else policy["peak"])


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

    limits = error_contract(op, policy)
    points = min(policy["points"], op["m"] * op["n"])
    integer = op["precision"].startswith("INT")
    checked = points if integer and (op.get("boundary") == "raw_gemm" or backend not in ("model", "cutlass_evt")) else 0
    for item in numeric.values():
        if (not isinstance(item, dict) or type(item.get("points")) is not int or item["points"] != points
                or type(item.get("int32_checked")) is not int or item["int32_checked"] != checked):
            raise ValueError("incomplete matrix or INT32 checks")
        for field in ("relative_l2", "peak"):
            value = item.get(field)
            if type(value) not in (int, float) or not 0 <= value <= limits[field]:
                raise ValueError(f"invalid matrix {field} evidence")


def sample_seed(stage, site, step):
    return int(digest([stage, site, step])[:16], 16)


def positions(m, n, count, seed=20261212, boundaries=()):
    rng = random.Random(seed)
    size = min(count, m * n)
    if size == m * n:
        return [divmod(i, n) for i in range(size)]
    corners = [(0, 0), (m-1, n-1), (m-1, 0), (0, n-1), (m//2, n//2)]
    points = set(corners[:size])
    # Include both sides of real tile/slab edges without increasing the
    # numerical budget or assigning different points to competitors.
    for height, width in boundaries:
        for dim, span, axis in ((m, height, 0), (n, width, 1)):
            if not span or span >= dim:
                continue
            for edge in (span, (dim - 1) // span * span):
                for j in (edge - 1, edge):
                    if len(points) < size:
                        points.add((j, n - 1) if axis == 0 else (m - 1, j))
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
        factor = x.new_tensor(1.0 / limit)
        return torch.where(x > 0, torch.mul(x, factor), torch.ones_like(x))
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
        return torch.div(norm(x, 1).clamp_min(1e-12), 448)
    if kind == "fp8_encode":
        return torch.div(x, args[1].view(-1, 1)).clip(-448, 448).to(torch.float8_e4m3fn)
    if kind == "global_scale":
        return torch.div(norm(x.flatten(), 0).clamp_min(1e-12).reshape(1), 2688)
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


class NumericError(ValueError):
    def __init__(self, message, **evidence):
        super().__init__(message)
        self.evidence = evidence


class Reference:
    representative = None

    def __init__(self, op, args, policy, *, seed=20261212, boundaries=()):
        import torch
        self.op, self.policy = op, policy
        if op["family"] != "matrix":
            self.expected = _quantization(op, args)
            return
        p, k = op["precision"], op["k"]
        self.seed = seed
        points = positions(op["m"], op["n"], policy["points"], seed, boundaries)
        self.boundaries = list(boundaries)
        self.row, self.col = (torch.tensor(v) for v in zip(*points))
        a = _decode(args[0], p, self.row, k, args[2] if p == "NVFP4" else None)
        w = _decode(args[1], p, self.col, k, args[3] if p == "NVFP4" else None)
        dot = (a * w).sum(1)
        self.expected = dot.bfloat16() if p == "BF16" else dot

    def check(self, binding, args):
        out = binding.run(args)
        result = self.output(out)
        if self.representative is not None:
            result["representative"] = self.representative._sample(out)
        return result

    def output(self, out):
        import torch
        integer = self.op["precision"].startswith("INT")
        shape, dtype = output_spec(self.op)
        if out.shape != shape or out.dtype != getattr(torch, dtype) or not out.is_contiguous():
            raise ValueError("output layout or dtype differs")
        if self.op["family"] != "matrix":
            if not torch.equal(out.view(torch.uint8), self.expected.view(torch.uint8)):
                different = out.view(torch.uint8) != self.expected.view(torch.uint8)
                raise NumericError("quantization bytes differ", kind="encoding", mismatched_bytes=int(different.sum()),
                                   total_bytes=different.numel())
            return dict(exact_bytes=out.numel() * out.element_size())
        if not integer and not torch.isfinite(out).all().item():
            raise NumericError("non-finite matrix output", kind="nonfinite", seed=self.seed,
                               nonfinite=int((~torch.isfinite(out)).sum()))
        return self._sample(out)

    def _sample(self, out):
        import torch
        integer = self.op["precision"].startswith("INT")
        actual = out[self.row, self.col].cpu()
        if integer and torch.equal(actual.long(), self.expected):
            return dict(points=len(actual), int32_checked=len(actual), relative_l2=0., peak=0., seed=self.seed)
        ref = self.expected.double()
        delta = actual.double() - ref
        l2 = float(delta.norm()) / max(float(ref.norm()), 1e-30)
        peak = float(delta.abs().max()) / max(float(ref.abs().max()), 1e-30)
        result = dict(points=len(ref), int32_checked=len(ref) if integer else 0, relative_l2=l2, peak=peak, seed=self.seed)
        if self.boundaries:
            result["boundaries"] = self.boundaries
        limits = error_contract(self.op, self.policy)
        failed = [k for k in ("relative_l2", "peak") if not result[k] <= limits[k]]
        if integer or failed:
            j = int(delta.abs().argmax())
            raise NumericError(f"matrix error L2={l2:g} peak={peak:g}", **result,
                               kind="int32_dot" if integer else "matrix_error", failed=failed, limits=limits,
                               position=[int(self.row[j]), int(self.col[j])],
                               actual=float(actual[j]), expected=float(ref[j]))
        return result
