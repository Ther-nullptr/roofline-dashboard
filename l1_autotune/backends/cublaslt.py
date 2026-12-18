"""Heuristic and opt-in CustomFind share AlgoCheck, timing and token-only replay."""
from statistics import median
from time import monotonic
import ctypes as C
from math import gcd
import re
import weakref

from . import Candidate, Unsupported
from .host import I, P, U, build, function, raw_output, stream, toolkit
from ..policy import positive

PRECISIONS = ("BF16", "INT8", "INT4", "FP8", "NVFP4")
OPTIONS = {"custom_find": lambda v: type(v) is bool, "recommendations": lambda v: v == "auto" or positive(v)}
LIMITS = ("recommendations",)


def probe(device, options):
    includes = toolkit() / "include"
    info = dict(available=False, families=["matrix"], method="Heuristic+CustomFind" if options.get("custom_find") else "Heuristic")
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
        cfg = dict(level="P0", token=raw.raw.hex(), version=self.version, attributes=list(info),
                   swizzle=None if rc else swizzle.value)
        if hasattr(self.lib, "lt_custom"):
            value = I()
            if not function(self.lib, "lt_custom", P, P)(self.obj, C.byref(value)):
                cfg["custom_option"] = value.value
        return cfg, required.value


def _scales(args):
    return (args[2].data_ptr(), args[3].data_ptr()) if len(args) == 4 else (None, None)


def tune(op, args, ctx):
    if op["precision"] != "FP8" or not (op.get("allow_fp8_fast_accum") or ctx.options.get("diagnostic_fast")):
        yield from _recommend(op, args, ctx, False)
        return
    # Two independent Heuristic requests. A missing mode must not hide the other.
    for fast in (False, True):
        try:
            yield from _recommend(op, args, ctx, fast)
        except TimeoutError:
            raise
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
    seen = set()
    searching = ctx.probed is not None
    if searching:
        out = raw_output(op)
        scratch = torch.empty(0, device="cuda", dtype=torch.uint8)
    for source, rank in _indices(plan, args, ctx, fast_accum, op, budget):
        if monotonic() >= ctx.options.get("deadline", float("inf")):
            raise TimeoutError("Lt discovery budget exhausted")
        try:
            cfg, used = plan.algorithm(rank)
            if used > budget:
                raise Unsupported("algorithm workspace")
            if cfg["token"] in seen:
                continue
            seen.add(cfg["token"])
            if fast_accum:
                cfg["fast_accum"] = True
            ms = None
            if searching:
                if scratch.numel() < used:
                    scratch.resize_(used)
                ms = _measure(plan, args, out, scratch, used)
        except (RuntimeError, Unsupported) as exc:
            ctx.record("rejected", rank=rank, source=source, fast_accum=fast_accum, reason=str(exc))
            continue
        ctx.record("recommended" if source == "upstream" else "enumerated", rank=rank,
                   attributes=cfg["attributes"], bytes=used, token=cfg["token"],
                   swizzle=cfg["swizzle"], fast_accum=fast_accum)
        yield Candidate("cublaslt", source, cfg, (so,), used, ms)


def _indices(plan, args, ctx, fast, op, budget):
    limit = ctx.options.get("recommendations", "auto")
    requested = 32 if limit == "auto" else limit
    while True:
        returned = I()
        rc = plan.recommend(plan.obj, requested, *_scales(args), C.byref(returned))
        ctx.record("heuristic", level="P0", fast_accum=fast, requested=requested,
                   returned=returned.value if not rc else None, status=rc, version=plan.version,
                   alignment_xw=_alignments(op), workspace=budget,
                   reduction="compute_type" if op["precision"] == "BF16" else "default",
                   possibly_truncated=not rc and requested == returned.value)
        if rc:
            if not ctx.options.get("custom_find"):
                check(rc, "Heuristic")
            break
        for rank in range(returned.value):
            yield "upstream", rank
        if limit != "auto" or returned.value < requested:
            break
        requested *= 2
    if not ctx.options.get("custom_find"):
        return
    ids_fn = function(plan.lib, "lt_ids", P, I, P, P)
    expand = function(plan.lib, "lt_expand", P, I, P)
    capacity, count = 32, I()
    while True:
        ids = (I * capacity)()
        rc = ids_fn(plan.obj, capacity, ids, C.byref(count))
        if rc or count.value < capacity:
            break
        capacity *= 2
    ctx.record("custom_find", fast_accum=fast, status=rc, ids=ids[:count.value] if not rc else [])
    if rc or not count.value:
        ctx.record("capability_gap", reason=f"AlgoGetIds status={rc}, no algorithms", fast_accum=fast)
        return
    for algo in ids[:count.value]:
        size = I()
        rc = expand(plan.obj, algo, C.byref(size))
        ctx.record("lt_combinations", algo=algo, fast_accum=fast, status=rc, count=size.value)
        if not rc:
            for index in range(size.value):
                yield "capability_enumeration", index


def _measure(plan, args, out, scratch, used):
    """Only Lt needs discovery timing. The model control path never enters here."""
    import torch
    call = (plan.obj, args[0].data_ptr(), args[1].data_ptr(), *_scales(args),
            out.data_ptr(), scratch.data_ptr(), used, stream())
    events = [torch.cuda.Event(enable_timing=True) for _ in range(8)]
    for _ in range(3):
        check(plan.launch(*call), "warmup")
    events[0].record()
    for event in events[1:]:
        check(plan.launch(*call), "matmul")
        event.record()
    events[-1].synchronize()
    ms = median(a.elapsed_time(b) for a, b in zip(events, events[1:]))
    if not 0 < ms < float("inf"):
        raise Unsupported("invalid Lt measurement")
    return ms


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
