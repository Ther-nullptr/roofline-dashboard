"""Only Profiler CSV timings nominate operations. Bind by exact manifest name."""
import csv
import ctypes as C
import math
import re
import subprocess
import time

from . import Candidate, Unsupported
from .cutlass_catalog import _paths, bridge, inventory, library, probe, profiler_env, split_options
from .host import I, P, U, function, raw_output, stream
from ..contracts import digest, file_hash
from ..policy import positive, series

TYPES = {"BF16": ("bf16", "bf16"), "INT8": ("s8", "s32"), "INT4": ("s4", "s32"),
         "FP8": ("fe4m3", "f32"), "NVFP4": ("f4", "f32")}
OPTIONS = {
    "integer_split_k": lambda v: series(v, positive),
    "fp8_split_k": lambda v: series(v, positive),
    "split_k_policy": lambda v: v in ("all", "underfilled"),
    "raster_order": lambda v: series(v, lambda x: x in ("heuristic", "along_m", "along_n")),
    "swizzle_size": lambda v: series(v, lambda x: type(x) is int and x in (1, 2, 4, 8)),
    "profiler_warmup": positive, "profiler_iterations": positive,
    "profiler_sleep_ms": lambda v: type(v) is int and v >= 0,
}


def validate_options(options):
    if options.get("split_k_policy") == "underfilled":
        axes = [options[k] for k in ("integer_split_k", "fp8_split_k") if k in options]
        if not axes or any(1 not in axis for axis in axes):
            raise ValueError("underfilled requires an explicit split list including 1")


def requests(op, options):
    """Expose equivalent views, including a contiguous single row stored as a column-major D."""
    p = op["precision"]
    src, dst = TYPES[p]
    kind = "block_scaled_gemm" if p == "NVFP4" else "gemm"
    split_option = {"INT8": "integer_split_k", "INT4": "integer_split_k", "FP8": "fp8_split_k"}.get(p)
    splits = options.get(split_option)
    if splits is not None and (not isinstance(splits, list) or not splits or
                               any(type(s) is not int or s < 1 for s in splits)):
        raise ValueError(f"{split_option} must be a list of positive integers")
    views = ["row"] if p == "NVFP4" else ["row", "column"]
    if (p.startswith("INT") or p == "FP8") and op["m"] == 1:
        views.append("direct_column")
    for view in views:
        order = "row" if view == "row" else "column"
        m, n = (op["n"], op["m"]) if view == "column" else (op["m"], op["n"])
        common = [f"--operation={kind}", f"--A={src}:row", f"--B={src}:column", f"--D={dst}:{order}",
                  f"--m={m}", f"--n={n}", f"--k={op['k']}", "--gemm_kind=universal",
                  "--accum=" + ("s32" if p.startswith("INT") else "f32")]
        for axis in ("raster_order", "swizzle_size"):
            if axis in options:
                common.append(f"--{axis}=" + ",".join(map(str, options[axis])))
        if splits and p == "FP8":
            # SM8x Stream-K uses the normal GEMM mode. Factor 1 selects
            # automatic decomposition, larger values emulate split-K.
            yield kind, view, [*common, "--split_k_mode=serial",
                               "--split_k_slices=" + ",".join(map(str, splits))]
            parallel = [str(s) for s in splits if s > 1]
            if parallel:
                yield kind, view, [*common, "--split_k_mode=parallel",
                                   "--split_k_slices=" + ",".join(parallel),
                                   "--ignore-kernels=*_stream_k*,*streamk*"]
            continue
        if splits:
            common.append("--split_k_slices=" + ",".join(map(str, splits)))
        yield kind, view, common


def parse(row, op, view, *, diagnostic_fast=False):
    mode = row["split_k_mode"]
    src, dst = TYPES[op["precision"]]
    order = "row" if view == "row" else "column"
    transpose = view == "column"
    shape = (op["n"], op["m"]) if transpose else (op["m"], op["n"])
    if row["Status"].lower() != "success" or row["Disposition"].lower() not in ("passed", "not_verified"):
        return None
    split = int(row["split_k_slices"])
    time_ms = float(row["Runtime"] or 0)
    kind = "block_scaled_gemm" if op["precision"] == "NVFP4" else "gemm"
    if (row["Provider"].lower() != "cutlass" or row["OperationKind"].lower() not in ("gemm", kind)
            or row["gemm_kind"] != "universal" or not 0 < time_ms < math.inf
            or (int(row["m"]), int(row["n"]), int(row["k"])) != (*shape, op["k"])
            or (row["A"], row["B"], row["D"]) != (src + ":row", src + ":column", dst + ":" + order)
            or (row["C"] != dst + ":" + order and not row["C"].startswith("void:"))
            or row["accum"] != ("s32" if op["precision"].startswith("INT") else "f32")
            or mode not in ("serial", "parallel") or split < 1 or int(row["batch_count"]) != 1
            or float(row["alpha"]) != 1 or float(row["beta"]) != 0):
        return None
    name = row["Operation"]
    if kind == "block_scaled_gemm" and ("ue4m3xf4" not in name or "vs16" not in name):
        return None
    if "fastaccum" in name and not (diagnostic_fast and op["precision"] == "FP8"):
        return None
    stream_k = "_stream_k" in name or "streamk" in name.lower()
    if stream_k and mode == "parallel":
        return None
    if mode == "serial" and split > 1 and op["precision"] == "BF16" and not stream_k:
        return None
    return dict(kernel=name, transpose=transpose, output_order=order,
                split=split, parallel=mode == "parallel", stream_k=stream_k,
                swizzle=int(row.get("swizzle_size") or 1), raster=row.get("raster_order") or "heuristic",
                cluster=[int(row.get(f"cluster_{dim}{suffix}") or 1)
                         for suffix in ("", "_fallback") for dim in "mnk"],
                tile=[int(row["cta_" + dim]) for dim in "mnk"], stages=int(row["stages"]))


def _binder(op, cfg, ctx, so):
    lib = C.CDLL(str(ctx.root / so))
    launch = function(lib, "manifest_run", C.c_char_p, P, P, P, P, P, P, P, P, P, I)
    raster = {"heuristic": 0, "along_m": 1, "along_n": 2}[cfg["raster"]]
    ld = op["m"] if cfg["output_order"] == "column" and not cfg["transpose"] else op["n"]
    flags = (I * 17)(op["m"], op["n"], op["k"], cfg["transpose"], cfg["split"], cfg["parallel"],
                     cfg["stream_k"], ctx.device["sms"], cfg["swizzle"], raster, *cfg["cluster"], ld)

    def call(args, scratch, required, query):
        out = raw_output(op)
        sa, sw = (args[2].data_ptr(), args[3].data_ptr()) if len(args) == 4 else (None, None)
        rc = launch(cfg["kernel"].encode(), flags, args[0].data_ptr(), args[1].data_ptr(), sa, sw,
                    out.data_ptr(), scratch, C.byref(required), stream(), int(query))
        if rc:
            raise Unsupported(f"Manifest binding status {rc}")
        return out
    return call


def _parallel_args(params, partitions):
    # The 2.x kernel rounds each K interval for cache-line alignment. The
    # Profiler reduction uses the CLI count verbatim, so pass the real count.
    if "--split_k_mode=parallel" not in params or not partitions:
        return params
    flag = next(arg for arg in params if arg.startswith("--split_k_slices="))
    requested = map(int, flag.split("=")[1].split(","))
    counts = dict.fromkeys(partitions.get(s, s) for s in requested)
    counts.pop(1, None)
    counts.pop(None, None)
    if not counts:
        return []
    return [arg if arg != flag else "--split_k_slices=" + ",".join(map(str, counts)) for arg in params]


def nomination(cfg):
    """Identity of a Profiler row, independent of host-side binding metadata."""
    return digest({k: cfg[k] for k in ("kernel", "transpose", "output_order", "split", "parallel",
                                       "stream_k", "swizzle", "raster", "cluster", "tile", "stages")})


def timed_rows(path, op, view, diagnostic=False):
    configs, malformed, total = {}, 0, 0
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            total += 1
            try:
                cfg = parse(row, op, view, diagnostic_fast=diagnostic)
            except (AttributeError, KeyError, TypeError, ValueError):
                malformed += 1
                continue
            if cfg is not None:
                configs[nomination(cfg)] = cfg
    return configs, total, malformed


def tune(op, args, ctx):
    if op["family"] != "matrix":
        raise Unsupported("GEMM only")
    exe, lib = _paths()
    so = bridge(ctx, lib)
    _, sha, deps = library(lib)
    if ctx.probed and (sha != ctx.probed["library_sha256"] or deps != ctx.probed.get("dependencies", deps)
                       or file_hash(exe) != ctx.probed["profiler_sha256"]):
        raise ValueError("Profiler or loaded CUTLASS library differs from probe")
    registered, tiles = inventory(ctx, so)
    options = split_options(op, ctx, tiles)
    folder = ctx.root / "profiler"
    folder.mkdir(exist_ok=True)
    env = profiler_env(lib)
    seen = set()
    partitions = {}
    failures = 0
    for kind, view, params in requests(op, options):
        if ctx.probed and kind + "_flags" in ctx.probed:
            requested = {arg[2:].split("=")[0] for arg in params if arg.startswith(
                ("--split_k_", "--raster_order=", "--swizzle_size="))}
            missing = requested - set(ctx.probed[kind + "_flags"])
            if missing:
                raise Unsupported(f"Profiler {kind} does not advertise {sorted(missing)}")
        counts = partitions.setdefault(view, {})
        params = _parallel_args(params, counts)
        if not params:
            continue
        output = folder / str(time.time_ns())
        cmd = [str(exe), "--mode=profile", *params, "--alpha=1", "--beta=0", "--batch_count=1",
               f"--warmup-iterations={ctx.options.get('profiler_warmup', 3)}",
               f"--profiling-iterations={ctx.options.get('profiler_iterations', 7)}", "--workspace-count=1",
               "--profiling-duration=0", "--providers=cutlass", "--verification-enabled=false",
               "--report-not-run=true", "--verbose=false", "--output=" + str(output)]
        if "profiler_sleep_ms" in ctx.options:
            cmd.append(f"--sleep-duration={ctx.options['profiler_sleep_ms']}")
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=ctx.options["timeout_s"])
        path = output.with_suffix(f".{kind}.csv")
        configs, total, malformed = {}, 0, 0
        if not proc.returncode and path.is_file():
            configs, total, malformed = timed_rows(path, op, view, options.get("diagnostic_fast", False))
        failures += int(bool(proc.returncode or malformed))
        ctx.record("profiler", level="P0", view=view, command=cmd, csv=str(path.relative_to(ctx.root)),
                   exit=proc.returncode, sha256=file_hash(path) if path.is_file() else None,
                   rows=total, malformed=malformed, valid_timings=len(configs),
                   diagnostic=(proc.stderr or proc.stdout)[-500:] if not configs else "")
        for key, cfg in configs.items():
            if cfg["kernel"] not in registered or (not options.get("diagnostic_fast")
                    and re.match(r"cutlass_(identity\d+|stream_k)_", cfg["kernel"])):
                ctx.record("unbound", config=cfg, reason="unregistered or extension-only instance")
                continue
            if key in seen:
                continue
            seen.add(key)
            size = U()
            try:
                _binder(op, cfg, ctx, so)(args, None, size, True)
                if size.value > op["workspace"]:
                    raise Unsupported("workspace exceeded")
            except Unsupported as e:
                ctx.record("unbound", config=cfg, reason=str(e))
                continue
            split = cfg["split"]
            if (op["precision"] == "FP8" and cfg["kernel"].startswith("cutlass_")
                    and not cfg["parallel"] and not cfg["stream_k"] and split > 1):
                # All legacy FP8 Universal entries of this layout share
                # the same input widths, K alignment and FP32 partials.
                if split not in counts:
                    partials = U()
                    try:
                        _binder(op, dict(cfg, parallel=True), ctx, so)(args, None, partials, 2)
                    except Unsupported as error:
                        ctx.record("parallel_query", view=view, split=split, reason=str(error))
                    count, rem = divmod(partials.value, 4 * op["m"] * op["n"])
                    if not rem and 0 < count <= split:
                        counts[split] = count
                        ctx.record("parallel_query", view=view, split=split,
                                   effective=count, workspace=partials.value)
                    else:
                        counts[split] = None
                        ctx.record("parallel_unavailable", view=view, split=split, workspace=partials.value)
                if counts[split] and counts[split] != split:
                    cfg["effective_split"] = counts[split]
            if op["precision"] == "FP8":
                match = re.match(r"cutlass_(identity\d+|stream_k)_", cfg["kernel"])
                if match:
                    cfg["compile_swizzle"] = match[1]
            level = "P1" if "compile_swizzle" in cfg else "P0"
            yield Candidate("cutlass", "upstream", dict(cfg, level=level, library_sha256=sha,
                                                        dependencies=deps), (so,), size.value)
    if failures:
        raise RuntimeError(f"{failures} Profiler invocation(s) failed or returned malformed rows")


def load(op, candidate, ctx):
    import torch
    _, sha, deps = library(_paths()[1])
    if sha != candidate.config["library_sha256"] or candidate.config.get("dependencies", deps) != deps:
        raise ValueError("CUTLASS library changed")
    call = _binder(op, candidate.config, ctx, candidate.files[0])
    scratch = torch.empty(candidate.workspace, dtype=torch.uint8, device="cuda")
    return lambda *args: call(args, scratch.data_ptr(), U(candidate.workspace), False)
