"""Use NVIDIA's rankings to seed adaptive screening, never to invent kernels."""
from collections import defaultdict
from importlib import metadata
import math
import re

from ..contracts import digest

# GEMM returns an unscaled staging buffer. EVT writes BF16 directly.
GEMM = {"BF16": "TST", "INT8": "BII", "FP8": "QQSSS"}
EVT = {"INT8": "BBTTIS", "FP8": "QQTST"}


def version():
    try:
        return metadata.version("nvidia-matmul-heuristics")
    except metadata.PackageNotFoundError:
        return None


def _route(cfg):
    name = cfg.get("kernel", cfg.get("origin", ""))
    target = "CUTLASS3" if name.startswith("cutlass3x_") else "CUTLASS"
    layout = "TN_COL_MAJOR" if cfg.get("output_order") == "column" else "NT_ROW_MAJOR"
    split = ("STREAM_K" if cfg.get("stream_k") else "OUT_OF_PLACE" if cfg.get("parallel")
             else "IN_PLACE" if cfg.get("split", 1) > 1 else "NONE")
    return target, layout, bool(cfg.get("transpose")), split, bool(cfg.get("fast_accum"))


def geometry(warps, instruction):
    if not warps or not instruction:
        return {}
    return dict(warp_count=list(warps), instruction=list(instruction))


def _extent(maximum, tiles):
    # CUTLASS get_log_tile / get_log_swizzle_size, expressed as a width.
    return next(w for w, minimum in ((8, 6), (4, 3), (2, 2), (1, 0))
                if maximum >= w and tiles >= minimum)


def _kernel(api, cfg, split, problem):
    """Translate the actual operation, never the closest GetGemmConfig result."""
    tile, counts, inst = cfg["tile"], cfg.get("warp_count"), cfg.get("instruction")
    if not counts or not inst or len(counts) != 3 or len(inst) != 3:
        return None
    if any(w <= 0 or t <= 0 or t % w for t, w in zip(tile, counts)):
        return None
    name = cfg.get("kernel", cfg.get("origin", ""))
    cluster = cfg.get("cluster") or (() if name.startswith("cutlass3x_") else (1, 1, 1))
    if len(cluster) < 3 or cluster[2] != 1 or not cfg["stages"]:
        return None
    # Mirror the public Identity and persistent scheduler geometry only for
    # nvMMH. The actual grid and partitioning always belong to CUTLASS.
    grid_m, grid_n = math.ceil(problem.M / tile[0]), math.ceil(problem.N / tile[1])
    swizzle = re.fullmatch(r"identity(\d+)", cfg.get("compile_swizzle") or "", re.I)
    if swizzle:
        width, order = _extent(int(swizzle[1]), grid_n), 1
    elif cfg.get("kernel", "").startswith("cutlass3x_"):
        width = _extent(cfg["swizzle"], min(grid_m, grid_n))
        if not all(cluster[:2]):
            return None
        m, n = (math.ceil(g / (width * c)) * width * c for g, c in zip((grid_m, grid_n), cluster))
        order = {"along_m": 1, "along_n": 0, "heuristic": int(n > m)}[cfg["raster"]]
    elif cfg.get("stream_k"):
        width, order = 1, int(grid_m < grid_n)
    elif cfg.get("raster") in ("along_m", "along_n"):
        width, order = cfg["swizzle"], int(cfg["raster"] == "along_m")
    else:
        return None
    if not (0 < split < 65536 and 0 < cfg["stages"] < 256 and 0 < width < 256
            and all(0 < v < 256 for v in cluster[:2]) and all(0 < v < 65536 for v in (*tile, *inst))):
        return None
    c = api.nvmmhKernelConfiguration()
    c.cta[:], c.instr[:], c.cluster[:] = tile, inst, cluster[:2]
    c.warp[:] = [t // w for t, w in zip(tile, counts)]
    c.splitK, c.loadStages, c.gridSwizzle, c.ctaOrder = split, cfg["stages"], width, order
    return c


_RUNTIME_FIELDS = frozenset({"generated_sha256", "library_sha256", "dependencies", "level",
                             "schedule_variant", "embedded", "effective_split", "collective"})


def estimate_key(cfg, split=None):
    # Strip post-measurement artifact/deployment metadata so pre-Profiler and exported configs hash identically.
    actual = cfg["split"] if split is None else split
    return digest({**{k: v for k, v in cfg.items() if k not in _RUNTIME_FIELDS and v is not None}, "split": actual})


def _query(op, precision, route, entries):
    import nvMatmulHeuristics as h

    target, layout, transpose, split, fast = route
    target = getattr(h.NvMatmulHeuristicsTarget, target)
    layout = getattr(h.NvMatmulHeuristicsMatmulLayout, layout)
    api = h.NvMatmulHeuristicsInterfaceEx(target, precision=precision,
            flags=h.NvMatmulHeuristicsFlags.PERF_MODEL_BASED_AUTO_TUNING)
    status = api.loadInternalDiscoverySetEx(precision, target, layout, None)
    m, n = (op["n"], op["m"]) if transpose else (op["m"], op["n"])
    problem = api.makeNvMatmulHeuristicsProblem((m, n, op["k"]), layout)
    backend = api.createBackend(target)
    estimates, errors = {}, {}
    try:
        props = h.NvMatmulHeuristicsBackendProperty
        api.setBackendPropertyValue(backend, props.SPLIT_K_KIND, getattr(h.NvMatmulHeuristicsSplitKKind, split))
        if op["precision"] == "FP8":
            api.setBackendPropertyValue(backend, props.DISABLE_FAST_ACC_FOR_FP8, int(not fast))
        if op.get("workspace"):
            api.setBackendPropertyValue(backend, props.WORKSPACE_SIZE, min(op["workspace"], (1 << 31) - 1))

        # Estimate before installing the callback. The target-only API cannot
        # specify a split scheduler. Use NVIDIA's backend-aware runtime metric there.
        for cfg, factor in entries:
            key = estimate_key(cfg, factor)
            if key in estimates:
                continue
            estimates[key] = None
            try:
                c = _kernel(api, cfg, cfg.get("effective_split", factor), problem)
                if c is None:
                    continue
                if split == "NONE":
                    seconds = api.estimateRuntime(precision, target, problem, c, None)
                else:
                    seconds = api.estimateSiliconMetricEx(precision, backend, problem, c,
                                h.NvMatmulHeuristicsSiliconMetric.RUNTIME_S, None)
                estimates[key] = seconds * 1e6 if 0 < seconds * 1e6 < math.inf else 0
            except Exception as exc:
                errors.setdefault("estimate", str(exc)[:300])

        available = {(*cfg["tile"], cfg["stages"], factor) for cfg, factor in entries}
        shapes = {k[:4] for k in available}
        recommendations = []
        try:
            api.backendSetCallbackProperty(backend,
                h.NvMatmulHeuristicsBackendPropertyCallbackKind.KERNEL_ADDITIONAL_VALIDITY_CHECK,
                lambda c: (*c.cta, c.loadStages) in shapes)
            for row in api.getEx(problem, len(available), backend):
                c = row["nvmmhKernelConfiguration"]
                recommendations.append((*c.cta, c.loadStages, c.splitK, c.gridSwizzle, c.ctaOrder,
                                        *c.cluster, *c.warp, *c.instr))
        except Exception as exc:
            errors["recommend"] = str(exc)[:300]
        return h.NvMatmulHeuristicsStatus(status).name, recommendations, estimates, errors
    finally:
        api.destroyBackend(backend)


def prioritize(op, ctx, items, *, evt=False):
    """Rank within each route. Keep every implementation, including unscored ones."""
    if not ctx.options.get("nvmmh", True):
        return list(items)
    precision = (EVT if evt else GEMM).get(op["precision"])
    installed = version()
    if not precision or not installed:
        ctx.record("nvmmh", status="unsupported_contract" if not precision else "missing",
                   precision=op["precision"], version=installed)
        return list(items)
    items = list(items)
    groups = defaultdict(list)
    for index, item in enumerate(items):
        cfg = item[1] if evt else item.config
        splits = ctx.options.get("stream_k_splits", [1]) if evt and cfg["stream_k"] else [cfg.get("split", 1)]
        groups[_route(cfg)].extend((index, cfg, factor) for factor in splits)
    priorities = {}
    for route, entries in groups.items():
        info = dict(version=installed, precision=precision, target=route[0], layout=route[1],
                    transpose=route[2], split_kind=route[3], fast_allowed=route[4],
                    scope="evt_proxy" if evt else "gemm",
                    grid_proxy=route[0] == "CUTLASS3" or route[3] == "STREAM_K",
                    accumulation_proxy=op["precision"] == "FP8",
                    requested=len({(*c["tile"], c["stages"], f) for _, c, f in entries}))
        try:
            status, configs, estimates, errors = _query(op, precision, route, [(c, f) for _, c, f in entries])
        except Exception as exc:
            ctx.record("nvmmh", **info, status="unavailable", reason=str(exc)[:500])
            continue
        projected = {}
        for rank, config in enumerate(configs):
            projected.setdefault(config[:5], rank)
        valid = {k: v for k, v in estimates.items() if v and 0 < v < math.inf}
        ranks = {v: i for i, v in enumerate(sorted(set(valid.values())))}
        hits = set()
        estimate_keys = {}
        for i, cfg, factor in entries:
            rank = projected.get((*cfg["tile"], cfg["stages"], factor), math.inf)
            if rank != math.inf:
                hits.add(i)
            ekey = estimate_key(cfg, factor)
            name = cfg.get("kernel") or cfg.get("origin")
            if name:
                label = f"{name}:{factor}" if evt and cfg.get("stream_k") else name
                estimate_keys[label] = ekey
            value = valid.get(ekey)
            # A single EVT build covers every authorized split of that template.
            priority = (ranks.get(value, math.inf), rank)
            priorities[i] = min(priorities.get(i, priority), priority)
        ctx.record("nvmmh", **info, status="prioritized" if hits or valid else "no_match",
                   discovery=status, recommendations=configs, projected_matches=len(hits),
                   method="EstimateRuntime" if route[3] == "NONE" else "EstimateSiliconMetricEx.RUNTIME_S",
                   estimates_us=valid, estimate_keys=estimate_keys, total=len(estimates),
                   invalid=sum(v == 0 for v in estimates.values()),
                   unavailable=sum(v is None for v in estimates.values()), errors=errors)
    return [items[i] for i in sorted(range(len(items)), key=lambda i: priorities.get(i, (math.inf, math.inf)))]
