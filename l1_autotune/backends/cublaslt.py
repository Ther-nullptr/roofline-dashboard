"""Ranked cuBLASLt recommendations, with a separate token-only replay path."""
import ctypes as C
from math import gcd
import re
import weakref

from . import Candidate, Unsupported
from .host import I, P, U, build, function, raw_output, stream, toolkit
from ..policy import positive

PRECISIONS = ("BF16", "INT8", "INT4", "FP8", "NVFP4")
OPTIONS = {"recommendations": lambda v: v == "auto" or positive(v)}
LIMITS = ("recommendations",)


def probe(device, options):
    includes = toolkit() / "include"
    info = dict(available=False, families=["matrix"], method="Heuristic")
    if not (includes / "cublasLt.h").is_file():
        return dict(info, reason="missing cuBLASLt headers")
    header = includes / "cublas_api.h"
    parts = re.findall(r"#define CUBLAS_VER_(?:MAJOR|MINOR|PATCH|BUILD)\s+(\d+)",
                       header.read_text()) if header.is_file() else []
    info["headers"] = ".".join(parts) or None
    if device:
        try:
            # Use the SONAME to see the same library already loaded by PyTorch.
            lib = C.CDLL("libcublasLt.so" + (f".{parts[0]}" if parts else ""))
            info["version"] = function(lib, "cublasLtGetVersion", result=U)()
        except (OSError, AttributeError) as exc:
            return dict(info, reason=str(exc))
    return dict(info, available=True, reason=None)


def check(rc, label):
    if rc == 15:
        raise Unsupported(f"{label}: CUBLAS_STATUS_NOT_SUPPORTED")
    if rc:
        raise RuntimeError(f"{label}: status {rc}")


def _alignments(op):
    x, w = (layout["alignment"] for layout in op["inputs"][:2])
    if op["slabs"] > 1:
        # A single algorithm must accept the offset of every activation slab.
        width = op["inputs"][0]["stride"][0]
        x = gcd(x, width * op["m"])
    return x, w


class Plan:
    def __init__(self, op, path):
        lib = C.CDLL(str(path))
        self.version = function(lib, "lt_version", result=U)()
        self.size = function(lib, "lt_size", result=U)()
        self.recommend = function(lib, "lt_recommend", P, I, P, P, P)
        self.validate = function(lib, "lt_check", P, I, P, P, P)
        self.lib = lib
        self.launch = function(lib, "lt_run", P, P, P, P, P, P, P, U, P)
        self.obj = P()
        create = function(lib, "lt_open", I, I, I, I, U, I, I, P)
        check(create(PRECISIONS.index(op["precision"]), op["m"], op["n"], op["k"],
                     op["workspace"], *_alignments(op), C.byref(self.obj)), "descriptor")
        weakref.finalize(self, function(lib, "lt_close", P, result=None), self.obj)

    def check_mode(self, expected):
        value = I()
        check(function(self.lib, "lt_fast_accum", P, P)(self.obj, C.byref(value)), "FAST_ACCUM")
        if value.value != int(expected):
            raise Unsupported("FP8 accumulation descriptor mismatch")

    def algorithm(self, index, token=None):
        raw = C.create_string_buffer(self.size)
        if token is not None:
            raw.raw = bytes.fromhex(token)
        info = (I * 5)()
        required = U()
        rc = self.validate(self.obj, index, raw, C.byref(required), info)
        if rc == -2:
            raise Unsupported("split reduction precision differs from accumulator")
        check(rc, "AlgoCheck")
        swizzle = I()
        rc = function(self.lib, "lt_swizzle", P, P)(self.obj, C.byref(swizzle))
        return dict(level="P0", token=raw.raw.hex(), version=self.version, attributes=list(info),
                    swizzle=None if rc else swizzle.value), required.value


def _scales(args):
    return (args[2].data_ptr(), args[3].data_ptr()) if len(args) == 4 else (None, None)


def tune(op, args, ctx):
    if op["precision"] != "FP8" or not op.get("allow_fp8_fast_accum"):
        yield from _recommend(op, args, ctx, False)
        return
    # Two independent Heuristic requests. A missing mode must not hide the other.
    for fast in (False, True):
        try:
            yield from _recommend(op, args, ctx, fast)
        except Exception as error:
            ctx.record("capability_gap" if isinstance(error, Unsupported) else "mode_error",
                       fast_accum=fast, reason=str(error)[:500])


def _recommend(op, args, ctx, fast_accum):
    if op["family"] != "matrix":
        raise Unsupported("cuBLASLt matmul only")
    flags = ["-DL1_AUTOTUNE_FP8_FAST"] if fast_accum else []
    so = build(ctx, "lt.cpp", [*flags, "-lcublasLt"])
    import torch
    # Do not offer the Heuristic space already occupied by model and inputs.
    budget = min(op["workspace"], torch.cuda.mem_get_info()[0])
    plan = Plan(dict(op, workspace=budget), ctx.root / so)
    if ctx.probed and plan.version != ctx.probed.get("version", plan.version):
        raise ValueError("cuBLASLt differs from probe")
    if op["precision"] == "FP8":
        plan.check_mode(fast_accum)
    limit = ctx.options.get("recommendations", "auto")
    requested = 32 if limit == "auto" else limit
    if type(requested) is not int or requested < 1:
        raise ValueError("recommendations must be a positive integer or 'auto'")
    seen = set()
    while True:
        returned = I()
        rc = plan.recommend(plan.obj, requested, *_scales(args), C.byref(returned))
        ctx.record("heuristic", level="P0", fast_accum=fast_accum, requested=requested, returned=returned.value if not rc else None,
                   status=rc, version=plan.version, alignment_xw=_alignments(op), workspace=budget,
                   reduction="compute_type" if op["precision"] == "BF16" else "default",
                   possibly_truncated=not rc and requested == returned.value)
        check(rc, "Heuristic")
        for i in range(returned.value):
            try:
                cfg, used = plan.algorithm(i)
                if used > budget:
                    raise Unsupported("algorithm workspace")
            except (RuntimeError, Unsupported) as exc:
                ctx.record("rejected", rank=i, fast_accum=fast_accum, reason=str(exc))
                continue
            if cfg["token"] in seen:
                continue
            seen.add(cfg["token"])
            ctx.record("recommended", rank=i, attributes=cfg["attributes"], bytes=used,
                       token=cfg["token"], swizzle=cfg["swizzle"], fast_accum=fast_accum)
            if fast_accum:
                cfg["fast_accum"] = True
            yield Candidate("cublaslt", "upstream", cfg, (so,), used)
        # Increase only the result buffer of the same Heuristic call. An explicit
        # user limit, including the bounded smoke setting, is always respected.
        if limit != "auto" or returned.value < requested:
            return
        requested *= 2


def load(op, candidate, ctx):
    import torch
    plan = Plan(op, ctx.root / candidate.files[0])
    if op["precision"] == "FP8":
        plan.check_mode(candidate.config.get("fast_accum", False))
    if plan.version != candidate.config["version"]:
        raise ValueError("cuBLASLt version differs")

    def restore():
        cfg, used = plan.algorithm(-1, candidate.config["token"])
        if candidate.config.get("fast_accum"):
            cfg["fast_accum"] = True
        if cfg != candidate.config or used != candidate.workspace or used > op["workspace"]:
            raise ValueError("algorithm identity or workspace differs")

    # An NVFP4 AlgoCheck needs the scale pointers even when the algorithm
    # token is frozen. Bind the first real slab before validating it once.
    pending = op["precision"] == "NVFP4"
    if not pending:
        restore()
    scratch = torch.empty(candidate.workspace, device="cuda", dtype=torch.uint8)

    def run(*args):
        nonlocal pending
        if pending:
            set_scales = function(plan.lib, "lt_set_scales", P, P, P)
            check(set_scales(plan.obj, *_scales(args)), "block scales")
            restore()
            pending = False
        out = raw_output(op)
        check(plan.launch(plan.obj, args[0].data_ptr(), args[1].data_ptr(), *_scales(args),
                          out.data_ptr(), scratch.data_ptr(), candidate.workspace, stream()), "matmul")
        return out
    return run
