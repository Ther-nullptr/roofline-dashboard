"""The portable part of an experiment. No CUDA or compiler imports."""
import hashlib
import json
import math
import os
from pathlib import Path

from . import policy

DEFAULT = Path(__file__).parent / "configs" / "llama3.json"
RAW = {"BF16": "bfloat16", "FP8": "float32", "NVFP4": "float32", "INT8": "int32", "INT4": "int32"}
ENCODING = {"BF16": "bf16", "FP8": "e4m3fn", "NVFP4": "e2m1_k16_ue4m3",
            "INT8": "s8", "INT4": "s4_low_first"}
ROUTES = {
    "BF16": ("fp32", "none", ()),
    "INT8": ("int32", "s8_row_channel", ("amax", "scale", "quantize")),
    "INT4": ("int32", "s4_row_channel_low_first", ("amax", "scale", "quantize", "pack")),
    "FP8": ("fp32", "e4m3fn_token_channel", ("fp8_scale", "fp8_encode")),
    "NVFP4": ("fp32", "e2m1_k16_ue4m3_two_global", ("global_scale", "block_scale", "nvfp4_pack")),
}


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def role_for(op, site):
    if op.get("boundary") == "raw_gemm":
        return None
    return site.rsplit(".", 1)[-1] if op["family"] == "matrix" and site else None


def binding_key(op, role=None):
    # Role-bound keys remain readable for archived prepacked-to-BF16 tables.
    if op.get("boundary") == "raw_gemm":
        return digest(op)
    return digest([op, role]) if role else digest(op)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_config(path=DEFAULT, *, search=None):
    defaults = json.loads(DEFAULT.read_text())
    cfg = {} if Path(path).resolve() == DEFAULT.resolve() else policy.read_object(path)
    if set(cfg) - set(defaults):
        raise ValueError(f"unknown configuration keys: {set(cfg) - set(defaults)}")
    for key in ("load", "budget", "measurement"):
        if not isinstance(cfg.get(key, {}), dict) or set(cfg.get(key, {})) - set(defaults[key]):
            raise ValueError(f"unknown {key} option")
        cfg[key] = {**defaults[key], **cfg.get(key, {})}
    mode = search or cfg.get("search", "native")
    if mode not in ("native", "guided_extended"):
        raise ValueError("choose native or use discover --policy for Agent-guided Extended")
    cfg["search"] = mode
    if mode == "guided_extended":
        tools = defaults["tools"]
        cut = tools["cutlass"]
        cut.update(schedule_extensions=True, build_supplement=True, stream_k_splits=[1])
        for axis in ("integer_split_k", "bf16_split_k", "fp8_split_k"):
            cut[axis] = sorted(set(cut[axis]) | {3, 6, 12, 24})
        tools["triton"]["expand_configs"] = True
        tools["cublaslt"]["custom_find"] = True
    if "tools" in cfg:
        cfg["tools"] = policy.select_tools(defaults["tools"], cfg["tools"])
    cfg = {**defaults, **cfg}
    if cfg["model"] != defaults["model"]:
        raise ValueError("this model adapter requires Llama-3-8B")
    policy.validate(cfg["tools"])
    if type(cfg["allow_fp8_fast_accum"]) is not bool:
        raise ValueError("allow_fp8_fast_accum must be boolean")
    for field in ("precisions", "families", "merged_projections"):
        values = cfg[field]
        if (not isinstance(values, list) or not all(isinstance(v, str) for v in values)
                or len(values) != len(set(values))):
            raise ValueError(f"{field} must be a list of unique names")
    if cfg["merged_projections"]:
        raise ValueError("merged projections belong to L2")
    if cfg["calibration_sizes"] != [] and not policy.series(cfg["calibration_sizes"], policy.positive):
        raise ValueError("calibration_sizes must contain distinct positive integers")
    for name, opts in cfg["tools"].items():
        for _, _, effective in policy.variants(opts):
            if mode == "native" and any(effective.get(f) for f in (*policy.EXTENSIONS, "build_supplement")):
                raise ValueError(f"{name} expansion requires guided_extended search")
    routes = cfg["precisions"]
    if not routes or set(routes) - set(ROUTES):
        raise ValueError("unknown or duplicate precision")
    if set(cfg["families"]) - {"matrix", *(step for _, _, steps in ROUTES.values() for step in steps)}:
        raise ValueError("unknown operator family")
    cap = cfg["workspace_mib"]
    if cap is not None and (type(cap) is not int or cap < 1):
        raise ValueError("workspace_mib must be null or a positive integer")
    for key, num in {**cfg["load"], **cfg["budget"],
                     **cfg["measurement"]}.items():
        if key in ("tie", "drift") or key.endswith(("relative_l2", "peak")):
            if type(num) not in (int, float) or not 0 < num < 1:
                raise ValueError(f"invalid fraction {key}")
        elif type(num) is not int or num < (0 if key == "offset" else 1):
            raise ValueError(f"invalid count {key}")
    m = cfg["measurement"]
    if any(m.get(prefix + field, 0) > m[field] for prefix in ("strict_", "bf16_strict_")
           for field in ("relative_l2", "peak")):
        raise ValueError("Strict must be at least as tight as Loose")
    if type(cfg["limit_per_family_phase"]) is not int or cfg["limit_per_family_phase"] < 0:
        raise ValueError("limit_per_family_phase must be a non-negative integer")
    for field in ("checkpoint", "dataset"):
        if not isinstance(cfg[field], str) or not cfg[field]:
            raise ValueError(f"expected {field} path")
        cfg[field] = os.path.expandvars(os.path.expanduser(cfg[field]))
        if "$" not in cfg[field]:
            cfg[field] = str(Path(cfg[field]).resolve())
    return cfg


def workspace_bytes(cfg, device_memory):
    # A stable upper bound for replay. Never preallocate this amount or put
    # transient free memory into a contract key.
    cap = cfg["workspace_mib"]
    if cap is None:
        return device_memory
    return min(cap << 20, device_memory) if device_memory else cap << 20


def layout(tensor):
    ptr = tensor.data_ptr()
    # cuBLASLt can distinguish guarantees up to the usual cudaMalloc alignment.
    # A view may start at a less aligned address than its allocation.
    return dict(shape=list(tensor.shape), stride=list(tensor.stride()),
                dtype=str(tensor.dtype).split(".")[-1], alignment=min(ptr & -ptr, 256))


def contract(precision, phase, family, m, n, k, args, workspace, *, allow_fp8_fast_accum=False):
    acc, recipe, steps = ROUTES[precision]
    matrix = family == "matrix"
    if not matrix and family not in steps:
        raise ValueError(f"{family} is not part of {precision}")
    if precision.startswith("INT") and k * (127 if precision == "INT8" else 7) ** 2 >= 2**31:
        raise ValueError("possible INT32 overflow")
    if precision == "NVFP4" and k % 16 or precision == "INT4" and k % 2:
        raise ValueError("unaligned sub-byte encoding")
    # Query/key projections may share activation-only work even with different N.
    op = dict(precision=precision, family=family, phase=phase, m=m, n=n if matrix else 0, k=k,
                recipe=ENCODING[precision] if matrix else recipe, inputs=[layout(t) for t in args], workspace=workspace,
                accumulator=acc if matrix else None,
                boundary="raw_gemm" if matrix else "activation_step")
    if matrix and precision == "FP8" and allow_fp8_fast_accum:
        op["allow_fp8_fast_accum"] = True
    if family == "scale":
        op["rounding"] = "mul_fp32_reciprocal"
    shape, dtype = output_spec(op)
    op["output"] = dict(shape=list(shape), dtype=dtype, layout="contiguous")
    return op


def output_spec(op):
    p, m, n, k = (op[key] for key in ("precision", "m", "n", "k"))
    if op.get("boundary") == "raw_gemm":
        return (m, n), RAW[p]
    return {
        "matrix": ((m, n), "bfloat16"), "amax": ((m,), "float32"),
        "scale": ((m,), "float32"), "quantize": ((m, k), "int8"),
        "pack": ((m, k // 2), "uint8"), "fp8_scale": ((m,), "float32"),
        "fp8_encode": ((m, k), "float8_e4m3fn"), "global_scale": ((1,), "float32"),
        "block_scale": ((math.ceil(m / 128) * math.ceil(k / 64) * 512,), "uint8"),
        "nvfp4_pack": ((m, k // 2), "uint8"),
    }[op["family"]]


def physical(op, backend=None):
    """The full raw output is a result. Only legacy contracts need staging."""
    if op.get("boundary") == "raw_gemm":
        if backend == "cutlass_evt":
            raise ValueError("EVT cannot implement the raw GEMM contract")
        return dict(op, staging=0, slabs=1)
    p, rows, n = op["precision"], op["m"], op["n"]
    if backend == "cutlass_evt" and op["family"] == "matrix":
        return dict(op, staging=0, slabs=1, path="fused_bf16")
    if op["family"] != "matrix" or p == "BF16":
        return dict(op, staging=0, slabs=1)
    per_row = n * (8 if p.startswith("INT") else 4)
    capacity = op["workspace"] // per_row
    # Equal slabs use one exact native implementation. K16 scales have 128-row tiles.
    height = next((r for r in range(min(capacity, rows), 0, -1) if rows % r == 0 and
                   (p != "NVFP4" or r == rows or r % 128 == 0)), None)
    if height is None:
        from .backends import Unsupported
        raise Unsupported("staged output cannot fit the workspace")
    used = height * per_row
    return dict(op, m=height, slabs=rows // height, staging=used, workspace=op["workspace"] - used)


def blocks(op, args):
    """Matrix input order is A,W,sA,sW[,A_K16,W_K16]. Tool inputs exclude global scales."""
    if (op.get("boundary") == "raw_gemm" or op.get("path") == "fused_bf16"
            or op["family"] != "matrix" or op["precision"] == "BF16"):
        yield args
        return
    for i in range(op["slabs"]):
        sub = (args[0].narrow(0, i * op["m"], op["m"]), args[1])
        if op["precision"] == "NVFP4":
            size = args[4].numel() // op["slabs"]
            sub += (args[4].narrow(0, i * size, size), args[5])
        yield sub
