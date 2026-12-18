"""Round-to-nearest quantization recipes for the model adapter."""
import math


def untile(storage, m, k):
    import torch
    # Inverse of the 128 x 4 scale-atom layout expected by CUDA block-scaled GEMM.
    tiles = storage.view(-1, math.ceil(k / 64), 32, 4, 4)
    rows = tiles.permute(0, 3, 2, 1, 4).reshape(-1, math.ceil(k / 64) * 4)
    return rows[:m, :k // 16].view(torch.float8_e4m3fn)


LEVELS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def original(p, family, x, *extra, thresholds=None):
    import torch
    import torch.nn.functional as F

    limit = 127 if p == "INT8" else 7
    if family == "amax":
        return x.abs().amax(dim=1)
    if family == "scale":
        return torch.where(x == 0, 1.0, x * (1.0 / limit))
    if family == "quantize":
        result = x * extra[0].reciprocal()[:, None]
        return result.round_().clamp_(-limit, limit).to(torch.int8)
    if family == "pack":
        low = x[:, ::2].to(torch.uint8) & 15
        high = (x[:, 1::2].to(torch.uint8) & 15) << 4
        return low | high
    if family == "fp8_scale":
        return x.abs().amax(dim=1).clamp_min_(1e-12).div_(448)
    if family == "fp8_encode":
        return (x / extra[0][:, None]).clamp_(-448, 448).to(torch.float8_e4m3fn)
    if family == "global_scale":
        return torch.linalg.vector_norm(x, ord=float("inf")).reshape(1).clamp_min_(1e-12).div_(2688)
    m, k = x.shape
    values = x.reshape(m, -1, 16)
    if family == "block_scale":
        maximum = values.abs().amax(2)
        blocks = (maximum / (6 * extra[0])).clamp_(0, 448).to(torch.float8_e4m3fn)
        raw = F.pad(blocks.view(torch.uint8), (0, -(k // 16) % 4, 0, -m % 128))
        return raw.view(-1, 4, 32, raw.shape[1] // 4, 4).permute(0, 3, 2, 1, 4).contiguous().flatten()
    if family == "nvfp4_pack":
        global_scale, scales = extra
        divisor = global_scale * scales.float()
        value = values / torch.where(divisor == 0, 1.0, divisor).unsqueeze(-1)
        if thresholds is None:
            thresholds = x.new_tensor(LEVELS)
        mag = value.abs()
        code = torch.bucketize(mag, thresholds)
        code += (code % 2 == 1) & (mag == thresholds[code.clamp_max(6)])
        code = (code + 8 * torch.signbit(value)).to(torch.uint8).reshape(m, k)
        return code[:, ::2] | (code[:, 1::2] << 4)
    raise ValueError(family)


def encode(p, tensor, step, global_scale=None):
    """Return codes, then scales. Activation steps are observable L1 calls."""
    if p == "BF16":
        return (tensor,)
    x = tensor.float()
    if p.startswith("INT"):
        scale = step("scale", step("amax", x))
        codes = step("quantize", x, scale)
        return (step("pack", codes) if p == "INT4" else codes), scale
    if p == "FP8":
        scale = step("fp8_scale", x)
        return step("fp8_encode", x, scale), scale
    if global_scale is None:
        global_scale = step("global_scale", x)
    blocks = step("block_scale", x, global_scale)
    return step("nvfp4_pack", x, global_scale, blocks), global_scale, blocks


def weights(p, tensor):
    """Pack once, bounding transient memory for large vocabulary heads."""
    import torch
    if p == "BF16":
        return (tensor,)
    scale = None
    if p == "NVFP4":
        scale = tensor.abs().amax().float().reshape(1).clamp_min_(1e-12).div_(2688)
    def step(family, *args):
        if family == "nvfp4_pack":
            return original(p, family, args[0], args[1], untile(args[2], *args[0].shape))
        return original(p, family, *args)
    pieces = [encode(p, part, step, scale) for part in tensor.split(1024)]
    if scale is not None:
        return torch.cat([v[0] for v in pieces]), scale, torch.cat([v[2] for v in pieces])
    return tuple(torch.cat(values) for values in zip(*pieces))


def operands(activation, weight):
    return tuple(t for pair in zip(activation, weight) for t in pair)


def matrix_args(activation, weight):
    """Only the codes and (for NVFP4) the K16 scales enter the dot product."""
    return (activation[0], weight[0], *activation[2:], *weight[2:])


def dequantize(raw, sa, sw):
    """Fixed ATen writeback. The input can be replayed without restoring it."""
    import torch
    row = sa if sa.numel() == 1 else sa[:, None]
    col = sw if sw.numel() == 1 else sw[None, :]
    scaled = raw.float().mul_(row) if raw.dtype == torch.int32 else raw * row
    return scaled.mul_(col).to(torch.bfloat16)


def linear(p, x, packed, step):
    activation = encode(p, x, step)
    raw = step("matrix", *matrix_args(activation, packed))
    return raw if p == "BF16" else dequantize(raw, activation[1], packed[1])


def partition(op):
    """Bound the model's eager intermediates, including INT64 bucket indices."""
    from ..backends import Unsupported
    family, m, k = op["family"], op["m"], op["k"]
    if family in ("scale", "global_scale"):
        return m, 0
    # Bytes per row for concurrently live torch intermediates.
    per_row = k * {"amax": 4, "fp8_scale": 4, "quantize": 5, "fp8_encode": 5, "pack": 2,
                   "block_scale": 6, "nvfp4_pack": 40}[family]
    reserved = (math.ceil(m/128) * math.ceil(k/64) * 512 + 28) if family == "nvfp4_pack" else 0
    rows = min(m, (op["workspace"] - reserved) // per_row)
    if family == "block_scale" and rows < m:
        rows = (rows // 128) * 128
    if rows <= 0:
        raise Unsupported("insufficient workspace for model quantization")
    return rows, rows * per_row + reserved


def bind_step(op, rows):
    import torch
    from ..contracts import output_spec
    p, family = op["precision"], op["family"]
    thresholds = torch.tensor(LEVELS, device="cuda") if family == "nvfp4_pack" else None
    shape, dtype = output_spec(op)

    def run(x, *extra):
        if family == "nvfp4_pack":
            extra = extra[0], untile(extra[1], *x.shape)
        if rows == op["m"]:
            return original(p, family, x, *extra, thresholds=thresholds)
        result = torch.empty(shape, device=x.device, dtype=getattr(torch, dtype))
        offset = 0
        for start in range(0, op["m"], rows):
            part = slice(start, start + rows)
            scales = tuple(v if v.numel() == 1 else v[part] for v in extra)
            value = original(p, family, x[part], *scales, thresholds=thresholds)
            result.view(-1)[offset:offset + value.numel()].copy_(value.flatten())
            offset += value.numel()
            del value
        return result
    return run
