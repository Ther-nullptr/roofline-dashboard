"""Only Profiler CSV timings nominate operations. Bind by exact manifest name."""
from collections import defaultdict
from dataclasses import replace
import csv
import ctypes as C
import math
import re
import subprocess
import time

from . import Candidate, Unsupported, nvmmh
from .cutlass_catalog import _paths, bridge, inventory, library, probe, profiler_env
from .host import I, P, U, function, raw_output, stream
from ..contracts import digest, file_hash
from ..policy import positive, series

TYPES = {"BF16": ("bf16", "bf16"), "INT8": ("s8", "s32"), "INT4": ("s4", "s32"),
         "FP8": ("fe4m3", "f32"), "NVFP4": ("f4", "f32")}
SPLIT_AXIS = {"BF16": "bf16_split_k", "INT8": "integer_split_k",
              "INT4": "integer_split_k", "FP8": "fp8_split_k"}
SPLIT_FIELDS = frozenset((*SPLIT_AXIS.values(), "stream_k_splits"))
OPTIONS = {
    "nvmmh": lambda v: type(v) is bool,
    "schedule_extensions": lambda v: type(v) is bool,
    "stream_k_splits": lambda v: series(v, positive) and 1 in v,
    "build_jobs": positive, "build_supplement": lambda v: type(v) is bool,
    "bf16_split_k": lambda v: series(v, positive) and 1 in v,
    "integer_split_k": lambda v: series(v, positive),
    "fp8_split_k": lambda v: series(v, positive),
    "raster_order": lambda v: series(v, lambda x: x in ("heuristic", "along_m", "along_n")),
    "swizzle_size": lambda v: series(v, lambda x: type(x) is int and x in (1, 2, 4, 8)),
    "profiler_workspace_count": positive,
    "profiler_batch_size": positive, "profiler_warmup": positive, "profiler_iterations": positive,
    "profiler_sleep_ms": lambda v: type(v) is int and v >= 0,
}


def requests(op, options, *, integer_parallel=False):
    """Expose equivalent views, including a contiguous single row stored as a column-major D."""
    p = op["precision"]
    src, dst = TYPES[p]
    kind = "block_scaled_gemm" if p == "NVFP4" else "gemm"
    split_option = SPLIT_AXIS.get(p)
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
        if splits and (p in ("BF16", "FP8") or integer_parallel):
            if p == "BF16":
                yield kind, view, common  # Never round serial partials through BF16.
            else:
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


def _stream_k(name):
    return "_stream_k" in name.lower() or "streamk" in name.lower()


def template_precisions(tool):
    """Ask the installed Profiler which input/output routes it sees on this GPU."""
    exe, lib = _paths()
    routes = {(src + ":row", src + ":column", dst): p for p, (src, dst) in TYPES.items()}
    found = set()
    for kind in ("gemm", "block_scaled_gemm"):
        if not tool.get(kind + "_flags"):
            continue
        cmd = [str(exe), "--operation=" + kind, "--mode=enumerate", "--providers=cutlass",
               "--profiling-enabled=false", "--verification-enabled=false", "--report-not-run=true"]
        proc = subprocess.run(cmd, env=profiler_env(lib), text=True, capture_output=True, timeout=30)
        if proc.returncode:
            continue
        rows = proc.stdout.partition("CSV Results:")[2].strip().splitlines()
        for row in csv.DictReader(rows):
            p = routes.get((row.get("A"), row.get("B"), row.get("D", "").partition(":")[0]))
            if not p or row.get("Provider", "").lower() != "cutlass":
                continue
            if p != "NVFP4" or ("ue4m3xf4" in row["Operation"] and "vs16" in row["Operation"]):
                found.add(p)
    return sorted(found)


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
    fast = "fastaccum" in name.lower()
    if fast and not (op["precision"] == "FP8" and (diagnostic_fast or op.get("allow_fp8_fast_accum"))):
        return None
    stream_k = _stream_k(name)
    if stream_k and mode == "parallel":
        return None
    if mode == "serial" and split > 1 and op["precision"] == "BF16" and not stream_k:
        return None
    # Profiler reports warp counts, not the per-warp tile required by NVIDIA.
    geometry = {}
    if row.get("op_class", "").lower() == "tensorop":
        try:
            geometry = nvmmh.geometry([int(row["warps_" + d]) for d in "mnk"],
                                      [int(row["inst_" + d]) for d in "mnk"])
        except (KeyError, TypeError, ValueError):
            pass  # An older CSV can still nominate a timed kernel.
    return dict(kernel=name, transpose=transpose, output_order=order, fast_accum=fast, **geometry,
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


def _parallel_groups(calls, partitions, registered):
    """Group only kernels with identical per-instance partition requests."""
    for kind, view, params, allowed, level in calls:
        if "--split_k_mode=parallel" not in params:
            yield kind, view, params, allowed, level
            continue
        groups = {}
        for name in sorted(allowed):
            args = _parallel_args(params, partitions.get((view, name)))
            if args:
                groups.setdefault(tuple(args), set()).add(name)
        for args, names in groups.items():
            flags = [a for a in args if not a.startswith("--kernels=")]
            if names != registered:
                flags.append("--kernels=" + ",".join(sorted(names)))
            yield kind, view, flags, names, level


def _batches(calls, size=None, ranks=None):
    # Each completed split request is recoverable even if a later request times out.
    for kind, view, params, allowed, level in calls:
        split = next((a for a in params if a.startswith("--split_k_slices=")), None)
        slices = split.split("=")[1].split(",") if split else [None]
        parallel = "--split_k_mode=parallel" in params
        names = sorted(allowed, key=lambda n: ((ranks or {}).get((view, parallel, n), math.inf), n))
        width = size or len(names)
        for value in slices:
            for start in range(0, len(names), width):
                batch = names[start:start + width]
                flags = params
                if width < len(names):
                    flags = [a for a in flags if not a.startswith("--kernels=")] + ["--kernels=" + ",".join(batch)]
                yield kind, view, [f"--split_k_slices={value}" if a == split else a for a in flags], set(batch), level


def _query_splits(op, cfg, ctx, so, args, counts, view):
    # Query effective K partitions from the single-slice descriptor before launching multi-slice runs.
    # BF16 must never run a serial split with intermediate BF16 rounding.
    option = SPLIT_AXIS.get(op["precision"])
    splits = ctx.options.get(option, ()) if cfg["split"] == 1 and option in ctx.options else (cfg["split"],)
    previous = ctx.options.get("_previous_options", {}).get(option, ())
    collective = cfg["kernel"].startswith("cutlass3x_")
    for split in splits:
        if split <= 1 or split in previous or (split in counts and (not collective or counts[split])):
            continue
        if collective:
            # Scheduler scratch is not an array of partial sums. Keep a request
            # if any observed launch configuration satisfies the exact binding.
            try:
                _binder(op, dict(cfg, parallel=True, split=split), ctx, so)(args, None, U(), True)
                counts[split] = split
            except Unsupported:
                counts[split] = None
            continue
        partials = U()
        info = dict(kernel=cfg["kernel"], view=view, split=split)
        try:
            _binder(op, dict(cfg, parallel=True, split=split), ctx, so)(args, None, partials, 2)
        except Unsupported as exc:
            counts[split] = None
            ctx.record("parallel_unavailable", **info, reason=str(exc))
            continue
        count, rem = divmod(partials.value, 4 * op["m"] * op["n"])
        counts[split] = count if not rem and 0 < count <= split else None
        ctx.record("parallel_query", **info, effective=counts[split], workspace=partials.value)


def _effective_runtime_axes(op, view, opts, name, desc):
    """Collapse 3.x swizzle/raster choices only when static 1x1x1 cluster makes schedules identical."""
    if _stream_k(name) or "_2sm" in name.lower() or (desc or {}).get("raw_cluster") != [1, 1, 1]:
        return opts.get("swizzle_size"), opts.get("raster_order")
    tile = (desc or {}).get("tile")
    m, n = (op["n"], op["m"]) if view == "column" else (op["m"], op["n"])
    tm, tn = tile[:2] if tile and len(tile) >= 2 else (0, 0)
    if tm <= 0 or tn <= 0:
        return opts.get("swizzle_size"), opts.get("raster_order")
    small = min(math.ceil(m / tm), math.ceil(n / tn))
    swizzles = None
    if "swizzle_size" in opts:
        seen, swizzles = set(), []
        for s in opts["swizzle_size"]:
            w = nvmmh._extent(s, small)
            if w not in seen:
                seen.add(w)
                swizzles.append(s)
    rasters = None
    if "raster_order" in opts:
        rasters = [opts["raster_order"][0]] if small <= 1 else list(opts["raster_order"])
    return swizzles, rasters


def _dedup_compile_swizzle(op, view, names, catalog, descriptors, pool=None):
    """The legacy column-output adapter swaps M/N again inside the kernel."""
    extent = op["m"] if view == "direct_column" else op["n"]
    universe = names if pool is None else (names | pool)
    buckets = {}
    passthrough = set()
    for name in universe:
        meta = catalog.get(name) or {}
        origin = meta.get("origin")
        match = re.fullmatch(r"identity(\d+)", meta.get("swizzle") or "", re.I)
        desc = (descriptors or {}).get(name) or {}
        tn = desc.get("tile", (0, 0))[1]
        if not origin or not match or tn <= 0 or desc.get("raw_cluster", [1, 1, 1]) != [1, 1, 1]:
            if name in names:
                passthrough.add(name)
            continue
        eff = nvmmh._extent(int(match[1]), math.ceil(extent / tn))
        buckets.setdefault((origin, eff, "fastaccum" in name.lower()), []).append(
            (bool(meta.get("variant")), int(match[1]), name))
    winners = {min(group)[2] for group in buckets.values()}
    kept = passthrough | (names & winners)
    return kept, len(names) - len(kept)


def _workspace_flag(options):
    """Preserve CUTLASS Profiler's native L2-evicting workspace rotation unless explicitly overridden."""
    if "profiler_workspace_count" in options:
        return [f"--workspace-count={options['profiler_workspace_count']}"]
    return []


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
                cfg["profiler_ms"] = float(row["Runtime"])
                configs[nomination(cfg)] = cfg
    return configs, total, malformed


def extension_name(name):
    match = re.match(r"cutlass_(identity\d+|stream_k)_", name)
    return match[1] if match else None


def profile_groups(op, options, registered, catalog, ctx, parallel_ready=(), descriptors=None):
    """Partition a mixed Manifest by actual launch controls, never by performance."""
    groups = {}
    requested = {a for a in ("swizzle_size", "raster_order") if a in options}
    available = set()
    variants = 0
    unknown = []
    for name in sorted(registered):
        meta = catalog.get(name, {})
        if meta.get("variant") or extension_name(name):
            if not (meta.get("variant") and options.get("schedule_extensions")):
                if ctx.probed is not None or not options.get("diagnostic_fast"):
                    if not meta:
                        unknown.append(name)
                    continue
            variants += 1
        # The Profiler supports runtime controls for eligible kernels. A standard
        # installation needs no project catalog. CSV reports requests, not effect.
        axes = requested.intersection(meta.get("runtime_axes", requested if name.startswith("cutlass3x_") else ()))
        available.update(axes)
        stream = meta.get("swizzle") == "StreamK" or _stream_k(name)
        groups.setdefault((tuple(sorted(axes)), stream, bool(meta.get("variant"))), set()).add(name)
    if unknown:
        ctx.record("capability_gap", reason="unverified schedule names without matching catalog",
                   count=len(unknown), example=unknown[0])
    supplement = (ctx.probed or {}).get("supplement", {})
    other_schedules = supplement.get("schedules", {}) if supplement.get("available") else {}
    if options.get("schedule_extensions") and not variants and not any(
            meta.get("variant") for meta in other_schedules.values()):
        ctx.record("capability_gap", reason="no registered schedule extensions for this library")
    if (options.get("stream_k_splits") and not any(stream for _, stream, _ in groups)
            and not any(meta.get("swizzle") == "StreamK" for meta in other_schedules.values())):
        ctx.record("capability_gap", reason="no legacy Stream-K functor available")
    if requested - available:
        ctx.record("capability_gap", reason="runtime scheduler fields not confirmed mutable",
                   axes=sorted(requested - available))
    pruned_swizzles, pruned_axes = 0, 0
    fast_ok = op["precision"] == "FP8" and (options.get("diagnostic_fast") or op.get("allow_fp8_fast_accum"))
    for (axes, stream, variant), names in groups.items():
        opts = {k: v for k, v in options.items() if k not in requested or k in axes}
        if "_previous_options" in options:
            axis = "stream_k_splits" if stream else SPLIT_AXIS.get(op["precision"])
            if not axis or variant:
                continue
            previous = options["_previous_options"].get(axis, (1,))
            opts[axis] = [n for n in options.get(axis, ()) if n not in previous]
            if not opts[axis]:
                continue
        if variant and not stream:
            opts["integer_split_k"] = opts["fp8_split_k"] = opts["bf16_split_k"] = [1]
        if stream:
            opts["integer_split_k"] = opts["fp8_split_k"] = opts["bf16_split_k"] = None
        integer = op["precision"] in ("INT8", "INT4")
        for kind, view, params in requests(op, opts, integer_parallel=integer):
            if stream:
                splits = [1] if variant else opts.get("stream_k_splits", [1])
                params += ["--split_k_mode=serial", "--split_k_slices=" + ",".join(map(str, splits))]
            allowed = names
            need_parallel = "--split_k_mode=parallel" in params
            if "_previous_options" in options and not stream and op["precision"] == "BF16" and not need_parallel:
                continue  # BF16's single-slice reference was already profiled.
            if need_parallel:
                allowed = names.intersection(parallel_ready)
                if not allowed:
                    ctx.record("capability_gap", precision=op["precision"],
                               reason="no matching parallel GEMM and reduction in this Manifest")
                    continue
            if descriptors is not None:
                order = "row" if view == "row" else "column"
                same_route = groups.get((axes, stream, False), set()) | groups.get((axes, stream, True), set())
                if need_parallel:
                    same_route = same_route.intersection(parallel_ready)
                route_pool = {n for n in same_route
                              if descriptors.get(n, {}).get("precision", "*") in (op["precision"], "*")
                              and descriptors.get(n, {}).get("order", "*") in (order, "*")
                              and (fast_ok or "fastaccum" not in n.lower())}
                allowed = allowed & route_pool
                allowed, dropped = _dedup_compile_swizzle(op, view, allowed, catalog, descriptors, pool=route_pool)
                pruned_swizzles += dropped
                if not allowed:
                    continue
                if axes:
                    by_axes = defaultdict(set)
                    orig_count = (len(opts.get("swizzle_size", (1,))) * len(opts.get("raster_order", ("heuristic",))))
                    for n in allowed:
                        swz, rst = _effective_runtime_axes(op, view, opts, n, descriptors.get(n, {}))
                        by_axes[tuple(swz or ()), tuple(rst or ())].add(n)
                    for (swz, rst), subset in by_axes.items():
                        eff_count = max(1, len(swz)) * max(1, len(rst))
                        pruned_axes += len(subset) * max(0, orig_count - eff_count)
                        sub_params = [a for a in params if not a.startswith(("--swizzle_size=", "--raster_order=", "--kernels="))]
                        if rst:
                            sub_params.append("--raster_order=" + ",".join(rst))
                        if swz:
                            sub_params.append("--swizzle_size=" + ",".join(map(str, swz)))
                        if subset != registered:
                            sub_params.append("--kernels=" + ",".join(sorted(subset)))
                        yield kind, view, sub_params, subset, "P1" if variant else "P0"
                    continue
            if allowed != registered:
                params.append("--kernels=" + ",".join(sorted(allowed)))
            yield kind, view, params, allowed, "P1" if variant else "P0"
    if pruned_swizzles or pruned_axes:
        ctx.record("pruning", equivalence_compile_swizzles=pruned_swizzles, equivalence_runtime_axes=pruned_axes)


def _pre_rank(op, ctx, calls, catalog, descriptors):
    """Order Profiler kernel batches with nvMMH before any GPU profiling runs."""
    if not descriptors or not ctx.options.get("nvmmh", True):
        return {}
    proxies, keys = [], []
    seen = set()
    for _, view, params, allowed, _ in calls:
        parallel = "--split_k_mode=parallel" in params
        order = "row" if view == "row" else "column"
        for name in sorted(allowed):
            token = (view, parallel, name)
            if token in seen or name not in descriptors:
                continue
            desc = descriptors[name]
            if not desc.get("tile") or not desc.get("stages"):
                continue
            seen.add(token)
            meta = catalog.get(name, {})
            stream = meta.get("swizzle") == "StreamK" or _stream_k(name)
            cfg = dict(kernel=name, transpose=view == "column", output_order=order,
                       fast_accum="fastaccum" in name.lower(), split=2 if parallel else 1,
                       parallel=parallel, stream_k=stream, swizzle=1, raster="heuristic",
                       tile=desc["tile"], stages=desc["stages"],
                       cluster=desc.get("cluster", [1, 1, 1, 1, 1, 1]))
            c_swz = meta.get("swizzle") or extension_name(name)
            if c_swz:
                cfg["compile_swizzle"] = c_swz
            for k in ("warp_count", "instruction"):
                if k in desc:
                    cfg[k] = desc[k]
            proxies.append(Candidate("cutlass", "upstream", cfg))
            keys.append((token, proxies[-1]))
    if not proxies:
        return {}
    ordered = nvmmh.prioritize(op, ctx, proxies)
    index_by_id = {id(item): i for i, item in enumerate(ordered)}
    return {token: index_by_id[id(item)] for token, item in keys}


def tune(op, args, ctx):
    if op["family"] != "matrix":
        raise Unsupported("GEMM only")
    info = ctx.probed or {}
    extra = info.get("supplement", {})
    errors = []
    if info.get("installed", True):
        try:
            exe, lib = _paths()
            _, sha, deps = library(lib)
            prior = ctx.options.get("_previous", {}).get("implementations", ())
            so = next((item["files"][0] for item in prior if item["config"]["library_sha256"] == sha), None)
            so = so or bridge(ctx, lib)
            yield from _profile(op, args, ctx, info, exe, lib, so, sha, deps)
        except Exception as exc:
            errors.append(f"installed Profiler: {exc}")
    if extra.get("available") and op["precision"] != "NVFP4" and not ctx.options.get("_native_only"):
        lib = ctx.root / "artifacts/cutlass/native_gemm.so"
        if "_extension_axes" in ctx.options:
            ctx = replace(ctx, options={**ctx.options, **ctx.options["_extension_axes"]})
        try:
            yield from _profile(op, args, ctx, extra, lib.with_name("cutlass_profiler"), lib,
                                str(lib.relative_to(ctx.root)), file_hash(lib), {}, embedded=True)
        except Exception as exc:
            errors.append(f"generated Profiler: {exc}")
    if errors:
        raise RuntimeError("; ".join(errors))
    if not info.get("installed", True) and not extra.get("available"):
        raise Unsupported(extra.get("reason", info.get("installed_gap")))


def _restore_splits(op, args, ctx, so, sha, parallel, partitions, tested):
    """Query new splits from the original single-slice bindings, without timing them again."""
    covered = defaultdict(set)
    for item in ctx.options["_previous"]["implementations"]:
        cfg = item["config"]
        if cfg["library_sha256"] != sha or cfg["stream_k"] or cfg.get("schedule_variant"):
            continue
        view = "column" if cfg["transpose"] else "direct_column" if cfg["output_order"] == "column" else "row"
        name = cfg["kernel"]
        if cfg["parallel"]:
            covered[view, name].add(cfg["split"])
            continue
        tested[view, name].add(cfg.get("effective_split", cfg["split"]))
        if cfg["split"] == 1 and (name in parallel or (op["precision"] != "BF16" and name.startswith("cutlass_"))):
            _query_splits(op, cfg, ctx, so, args, partitions.setdefault((view, name), {}), view)
    return covered


def _profile(op, args, ctx, info, exe, lib, so, sha, deps, *, embedded=False):
    if info and (sha != info["library_sha256"] or deps != info.get("dependencies", deps)
                 or file_hash(exe) != info["profiler_sha256"]):
        raise ValueError("Profiler or loaded CUTLASS library differs from probe")
    registered, _, parallel, descriptors = inventory(ctx, so, op["precision"], descriptors=True)
    options = ctx.options
    folder = ctx.root / "profiler"
    folder.mkdir(exist_ok=True)
    env = profiler_env(lib)
    seen = set()
    partitions = {}
    tested_effective = defaultdict(set)
    failures = 0
    catalog = info.get("schedules", {})
    calls = list(profile_groups(op, options, registered, catalog, ctx, parallel, descriptors=descriptors))
    if "_previous" in options:
        covered = _restore_splits(op, args, ctx, so, sha, parallel, partitions, tested_effective)
    ranks = _pre_rank(op, ctx, calls, catalog, descriptors)
    grouped = _parallel_groups(calls, partitions, registered)
    batch_size = options.get("profiler_batch_size", 64)
    dedup_splits = over_budget = 0
    for kind, view, params, allowed, level in _batches(grouped, batch_size, ranks):
        is_parallel = "--split_k_mode=parallel" in params
        split_arg = next((a for a in params if a.startswith("--split_k_slices=")), None)
        slice_text = split_arg.split("=")[1] if split_arg else None
        slice_val = int(slice_text) if slice_text and "," not in slice_text else None
        if is_parallel and "_previous" in options:
            missing = {n for n in allowed if (view, n) not in partitions}
            if missing:
                ctx.record("capability_gap", reason="no single-slice binding for parallel supplement",
                           view=view, count=len(missing))
            allowed -= missing
            kept = {n for n in allowed if slice_val not in covered[view, n]}
            dedup_splits += len(allowed) - len(kept)
            allowed = kept
            if not allowed:
                continue
        # manifest.cpp binds one INT32/FP32 partial per effective partition.
        # Skip impossible parallel launches before Profiler allocates the partials.
        if is_parallel and slice_val * op["m"] * op["n"] * 4 > op["workspace"]:
            over_budget += len(allowed)
            continue
        is_stream = all(catalog.get(n, {}).get("swizzle") == "StreamK" or _stream_k(n) for n in allowed)
        if slice_val and slice_val > 1 and not is_stream and not is_parallel:
            kept = set()
            for n in sorted(allowed):
                known = partitions.get((view, n)) if n.startswith("cutlass_") else None
                eff = known.get(slice_val) if known is not None else None
                if eff is not None and eff >= 1:
                    if eff in tested_effective[(view, n)]:
                        dedup_splits += 1
                        continue
                    tested_effective[(view, n)].add(eff)
                kept.add(n)
            allowed = kept
            if not allowed:
                continue
        if allowed != registered:
            params = [a for a in params if not a.startswith("--kernels=")] + ["--kernels=" + ",".join(sorted(allowed))]
        if kind + "_flags" in info:
            requested = {arg[2:].split("=")[0] for arg in params if arg.startswith(
                ("--split_k_", "--raster_order=", "--swizzle_size="))}
            missing = requested - set(info[kind + "_flags"])
            if missing:
                ctx.record("capability_gap", reason=f"Profiler {kind} does not advertise {sorted(missing)}")
                if missing & {"split_k_mode", "split_k_slices"} and (is_parallel or "_previous" in options):
                    continue
                params = [a for a in params if a[2:].split("=")[0] not in missing]
        ws_flag = _workspace_flag(options)
        output = folder / str(time.time_ns())
        cmd = [str(exe), "--mode=profile", *params, "--alpha=1", "--beta=0", "--batch_count=1",
               f"--warmup-iterations={ctx.options.get('profiler_warmup', 3)}",
               f"--profiling-iterations={ctx.options.get('profiler_iterations', 7)}", *ws_flag,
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
        ctx.record("profiler", library_sha256=sha, level=level, view=view, command=cmd, csv=str(path.relative_to(ctx.root)),
                   exit=proc.returncode, sha256=file_hash(path) if path.is_file() else None,
                   rows=total, malformed=malformed, valid_timings=len(configs),
                   diagnostic=(proc.stderr or proc.stdout)[-500:] if not configs else "")
        for key, cfg in configs.items():
            name = cfg["kernel"]
            if name not in allowed:
                ctx.record("unbound", config=cfg, reason="outside registered schedule group")
                continue
            meta = catalog.get(name, {})
            if meta:
                cfg.update(compile_swizzle=meta["swizzle"], schedule_variant=meta["variant"])
            elif extension_name(name):
                # Historical diagnostic bundles have no build manifest.
                cfg.update(compile_swizzle=extension_name(name), schedule_variant=True)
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
            legacy = name.startswith("cutlass_") and (op["precision"] == "FP8" or op["precision"].startswith("INT"))
            if ((legacy or (name in parallel and split == 1))
                    and not cfg["parallel"] and not cfg["stream_k"] and not cfg.get("schedule_variant")):
                counts = partitions.setdefault((view, name), {})
                _query_splits(op, cfg, ctx, so, args, counts, view)
                if split == 1:
                    tested_effective[(view, name)].add(1)
                if counts.get(split) and counts[split] != split:
                    cfg["effective_split"] = counts[split]
            variant = cfg.get("schedule_variant", False)
            if embedded:
                cfg["embedded"] = True
            cfg.update(level="P1" if variant else "P0", library_sha256=sha, dependencies=deps)
            elapsed = cfg.pop("profiler_ms")
            yield Candidate("cutlass", "official_template" if variant else "upstream", cfg, (so,), size.value, elapsed)
    unavailable = sum(v is None for (_, name), counts in partitions.items() if name.startswith("cutlass3x_")
                      for v in counts.values())
    if dedup_splits or over_budget or unavailable:
        ctx.record("pruning", equivalence_splits=dedup_splits, parallel_workspace=over_budget,
                   parallel_unbound=unavailable)
    if failures:
        raise RuntimeError(f"{failures} Profiler invocation(s) failed or returned malformed rows")


def load(op, candidate, ctx):
    import torch
    if candidate.config.get("embedded"):
        from ..runtime import _artifact_hash
        sha, deps = _artifact_hash(ctx.root / candidate.files[0]), {}
    else:
        _, sha, deps = library(_paths()[1])
    if sha != candidate.config["library_sha256"] or candidate.config.get("dependencies", deps) != deps:
        raise ValueError("CUTLASS library changed")
    call = _binder(op, candidate.config, ctx, candidate.files[0])
    scratch = torch.empty(candidate.workspace, dtype=torch.uint8, device="cuda")
    return lambda *args: call(args, scratch.data_ptr(), U(candidate.workspace), False)
