"""Heuristic and opt-in CustomFind share AlgoCheck and token-only replay."""
from collections import Counter, deque
from time import monotonic
import ctypes as C
from math import gcd
import os
import re
import weakref

from . import Candidate, Unsupported
from .host import I, P, U, build, function, raw_output, stream, toolkit
from ..contracts import digest
from ..policy import positive

PRECISIONS = ("BF16", "INT8", "INT4", "FP8", "NVFP4")
OPTIONS = {"custom_find": lambda v: type(v) is bool, "max_checks": positive,
           "recommendations": lambda v: v == "auto" or positive(v)}
LIMITS = ("recommendations", "max_checks")
# The logger is process-global. Only a dedicated L1 CLI worker may use it.
WORKER_HINTS = False
_NO_EFFECT = b"Fast accumulation attribute has no effect on the current GPU"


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

    def counts(self):
        totals = (I * 3)()
        errors = {}
        callback = C.CFUNCTYPE(None, I, U)
        accepted = function(self.lib, "lt_counts", P, P, callback)(self.obj, totals, callback(errors.__setitem__))
        return dict(count=totals[0], duplicates=totals[1], workspace_exceeded=totals[2],
                    accepted=accepted, reduction_rejected=errors.pop(-2, 0),
                    rejected_by_status={str(code): n for code, n in errors.items()})

    def check_mode(self, expected):
        value = I()
        check(function(self.lib, "lt_fast_accum", P, P)(self.obj, C.byref(value)), "FAST_ACCUM")
        if value.value != int(expected):
            raise Unsupported("FP8 accumulation descriptor mismatch")

    def checkpoint(self, algo):
        parts = []
        emit = C.CFUNCTYPE(None, P, U)
        read = function(self.lib, "lt_checkpoint", P, I, emit, result=U)
        cursor = read(self.obj, algo, emit(lambda p, n: parts.append(C.string_at(p, n).hex() if n else "")))
        return dict(cursor=cursor, seeds=parts[0], space=digest(parts))

    def restore(self, row):
        seeds = bytes.fromhex(row["seeds"])
        restore = function(self.lib, "lt_restore", P, I, U, P, U)
        check(restore(self.obj, row["algo"], row["cursor"], seeds, len(seeds)), "CustomFind cursor")
        if self.checkpoint(row["algo"])["space"] != row["space"]:
            raise ValueError("CustomFind seeds or capabilities changed")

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


def _request(plan, args, observe):
    """Read a hint on the actual query, without enabling logging during timing."""
    if not observe or not WORKER_HINTS or any(k.startswith("CUBLASLT_LOG") for k in os.environ):
        return plan.recommend(*args), False
    try:
        callback = function(plan.lib, "cublasLtLoggerSetCallback", P)
        mask = function(plan.lib, "cublasLtLoggerSetMask", I)
    except AttributeError:
        return plan.recommend(*args), False
    ignored = False

    @C.CFUNCTYPE(None, I, C.c_char_p, C.c_char_p)
    def hint(level, name, message):
        nonlocal ignored
        if name == b"cublasLtMatmulAlgoGetHeuristic" and message == _NO_EFFECT:
            ignored = True

    if callback(hint):
        return plan.recommend(*args), False
    try:
        enabled = mask(4) == 0  # cuBLASLt performance hints
        rc = plan.recommend(*args)
        return rc, enabled and not rc and ignored
    finally:
        mask(0)
        callback(None)


class _Accumulation:
    """Evidence local to one FP8 descriptor, never shared across tools or shapes."""
    def __init__(self):
        self.regular = set()
        self.seeds = {False: [], True: []}
        self.ignored = False
        self.merged = 0
        self.expanded_budget = None
        self.reused = False

    def duplicate(self, fast, route, cfg, workspace):
        key = (cfg["version"], cfg["token"], workspace)
        if route == "heuristic":
            self.seeds[fast].append(key)
        if self.ignored and key in self.regular:
            self.merged += 1
            return True
        if not fast:
            self.regular.add(key)
        return False

    def reuse_expansion(self, budget):
        return (self.ignored and self.expanded_budget == budget and bool(self.seeds[False])
                and self.seeds[False] == self.seeds[True])


def tune(op, args, ctx):
    if "_previous" in ctx.options:
        yield from _resume(op, args, ctx)
        return
    if op["precision"] != "FP8" or not (op.get("allow_fp8_fast_accum") or ctx.options.get("diagnostic_fast")):
        yield from _recommend(op, args, ctx, False)
        return
    modes = _Accumulation()
    for fast in (False, True):
        try:
            yield from _recommend(op, args, ctx, fast, modes)
        except TimeoutError:
            raise
        except Exception as error:
            ctx.record("capability_gap" if isinstance(error, Unsupported) else "mode_error",
                       fast_accum=fast, reason=str(error)[:500])
    ctx.record("lt_fast_accum", effect="ignored" if modes.ignored else "unknown",
               hint=_NO_EFFECT.decode() if modes.ignored else None,
               merged=modes.merged, reused_expansion=modes.reused)


def _resume(op, args, ctx):
    """Resume only incomplete IDs, with the original ordered seeds and workspace."""
    records = ctx.options["_lt_records"]
    prior = ctx.options["_previous"]["implementations"]
    modes = _Accumulation()
    modes.ignored = any(r["event"] == "lt_fast_accum" and r["effect"] == "ignored" for r in records)
    if modes.ignored:
        modes.regular.update((item["config"]["version"], item["config"]["token"], item["workspace"])
                             for item in prior)
    previous = [r for r in records if r["event"] == "lt_combinations"]
    if not ctx.options.get("custom_find") or not previous:
        raise ValueError("missing CustomFind evidence")
    if not any(r["incomplete"] for r in previous):
        ctx.record("skipped", reason="no incomplete CustomFind IDs")
        return
    for fast in (False, True):
        history = [r for r in previous if r["fast_accum"] == fast]
        pending = {r["algo"]: r for r in history if r["incomplete"]}
        if not pending:
            continue
        if fast and not op.get("allow_fp8_fast_accum"):
            raise ValueError("FastAccum is disabled")
        queries = [r for r in records if r["event"] == "heuristic" and r["fast_accum"] == fast]
        ids = [r["ids"] for r in records if r["event"] == "custom_find" and r["fast_accum"] == fast]
        if not queries or len(ids) != 1 or Counter(ids[0]) != Counter(r["algo"] for r in history):
            raise ValueError("incomplete CustomFind evidence")
        if any(not {"cursor", "space", "seeds"} <= r.keys() for r in pending.values()):
            raise ValueError("missing CustomFind cursor")
        used = sum(r["count"] for r in history)
        if used < ctx.options["max_checks"]:
            yield from _recommend(op, args, ctx, fast, modes, (pending, used, queries[-1]))
    if modes.merged:
        ctx.record("pruning", merged_fast_accum=modes.merged)


def _recommend(op, args, ctx, fast_accum, modes=None, resume=None):
    if op["family"] != "matrix":
        raise Unsupported("cuBLASLt matmul only")
    flags = ["-DL1_AUTOTUNE_FP8_FAST"] if fast_accum else []
    so = build(ctx, "lt.cpp", [*flags, "-lcublasLt"])
    import torch
    # Do not offer the Heuristic space already occupied by model and inputs.
    budget = min(op["workspace"], torch.cuda.mem_get_info()[0])
    if resume:
        pending, spent, query = resume
        if budget < query["workspace"]:
            raise ValueError("insufficient memory for original CustomFind workspace")
        budget = query["workspace"]
    plan = Plan(dict(op, workspace=budget), ctx.root / so)
    if ctx.probed and plan.version != ctx.probed.get("version", plan.version):
        raise ValueError("cuBLASLt differs from probe")
    if op["precision"] == "FP8":
        plan.check_mode(fast_accum)
    original_rank = function(plan.lib, "lt_rank", P, I)
    if resume:
        if plan.version != query["version"]:
            raise ValueError("CustomFind version changed")
        check(function(plan.lib, "lt_set_scales", P, P, P)(plan.obj, *_scales(args)), "block scales")
        tokens = b"".join(bytes.fromhex(c["config"]["token"])
                          for c in ctx.options["_previous"]["implementations"]
                          if c["config"].get("fast_accum", False) == fast_accum)
        function(plan.lib, "lt_remember", P, P, U, result=None)(plan.obj, tokens, len(tokens))
        indices = _expand(plan, pending, ctx, fast_accum, ctx.options.get("deadline", float("inf")), pending, spent)
    else:
        indices = _indices(plan, args, ctx, fast_accum, op, budget, modes)
    for route, index, offset in indices:
        source = "upstream" if route == "heuristic" else "capability_enumeration"
        rank = offset + original_rank(plan.obj, index)
        cfg, used = plan.algorithm(index)
        if modes and modes.duplicate(fast_accum, route, cfg, used):
            continue
        if fast_accum:
            cfg["fast_accum"] = True
        ctx.record("recommended" if source == "upstream" else "enumerated", rank=rank, route=route,
                   attributes=cfg["attributes"], bytes=used, token=cfg["token"],
                   swizzle=cfg["swizzle"], fast_accum=fast_accum)
        yield Candidate("cublaslt", source, cfg, (so,), used)


def _indices(plan, args, ctx, fast, op, budget, modes=None):
    limit = ctx.options.get("recommendations", "auto")
    requested = 32 if limit == "auto" else limit
    deadline = ctx.options.get("deadline", float("inf"))
    while True:
        if monotonic() >= deadline:
            raise TimeoutError("Lt discovery budget exhausted")
        returned = I()
        request = (plan.obj, requested, *_scales(args), C.byref(returned))
        rc, ignored = _request(plan, request, fast and modes and not modes.ignored)
        if ignored:
            modes.ignored = True
        counts = plan.counts()
        ctx.record("heuristic", **counts, level="P0", fast_accum=fast, requested=requested,
                   returned=returned.value if not rc else None, status=rc, version=plan.version,
                   alignment_xw=_alignments(op), workspace=budget,
                   reduction="compute_type" if op["precision"] == "BF16" else "default",
                   possibly_truncated=not rc and requested == returned.value)
        if rc:
            if not ctx.options.get("custom_find"):
                check(rc, "Heuristic")
            break
        for index in range(counts["accepted"]):
            yield "heuristic", index, 0
        if limit != "auto" or returned.value < requested:
            break
        requested *= 2
    if not ctx.options.get("custom_find"):
        return
    if fast and modes and modes.reuse_expansion(budget):
        modes.reused = True
        return
    ids_fn = function(plan.lib, "lt_ids", P, I, P, P)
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
    yield from _expand(plan, ids[:count.value], ctx, fast, deadline)
    if modes and not fast:
        modes.expanded_budget = budget


def _expand(plan, ids, ctx, fast, deadline, prior=None, spent=0):
    prepare = function(plan.lib, "lt_prepare", P, I, P, P)
    expand = function(plan.lib, "lt_expand", P, I, I)
    pending = deque()
    totals, errors = {}, {}
    remaining = ctx.options.get("max_checks", 131072) - spent
    for algo in ids:
        if monotonic() >= deadline:
            break
        caps, limited = I(), I(-1)
        if prior:
            plan.restore(prior[algo])
            rc = 0
        else:
            rc = prepare(plan.obj, algo, C.byref(caps), C.byref(limited))
        if limited.value >= 0:
            counts = plan.counts()
            ctx.record("lt_limited", algo=algo, fast_accum=fast, status=limited.value, **counts)
            for index in range(counts["accepted"]):
                yield "limited", index, 0
        if rc:
            ctx.record("lt_combinations", algo=algo, fast_accum=fast, status=rc, count=0,
                       cap_errors=0, incomplete=False)
            continue
        totals[algo] = Counter(count=0, accepted=0, duplicates=0, workspace_exceeded=0, reduction_rejected=0,
                               cap_errors=caps.value)
        errors[algo] = Counter()
        pending.append(algo)

    chunk = min(1024, max(1, remaining // max(1, len(pending))))
    while pending and remaining and monotonic() < deadline:
        algo = pending.popleft()
        offset = totals[algo]["count"] + (prior[algo]["count"] if prior else 0)
        more = expand(plan.obj, algo, min(chunk, remaining))
        counts = plan.counts()
        errors[algo].update(counts.pop("rejected_by_status"))
        totals[algo].update(counts)
        remaining -= counts["count"]
        if more:
            pending.append(algo)
        for index in range(counts["accepted"]):
            yield "custom_find", index, offset

    for algo, counts in totals.items():
        checkpoint = plan.checkpoint(algo) if algo in pending else {}
        if prior:
            checkpoint["resume_from"] = prior[algo]["cursor"]
        ctx.record("lt_combinations", algo=algo, fast_accum=fast, status=0, **counts,
                   rejected_by_status=dict(errors[algo]), incomplete=algo in pending, **checkpoint)
    if monotonic() >= deadline:
        raise TimeoutError("Lt discovery budget exhausted")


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
