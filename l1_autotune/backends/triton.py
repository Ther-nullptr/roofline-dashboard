"""Run the decorated upstream GEMM as a unit, or autotune a named project template."""
from contextlib import contextmanager
from copy import copy
import ctypes as C
from hashlib import sha256
import importlib
import importlib.metadata
import importlib.util
import inspect
import math
import os
from pathlib import Path
import re
import subprocess
from uuid import UUID
import weakref

from . import Candidate, Unsupported
from .host import I, P, function, stream
from ..contracts import output_spec, file_hash
from ..hardware import driver

OPTIONS = {"expand_configs": lambda v: type(v) is bool, "pruning": lambda v: v in ("auto", "upstream", "early_only")}


def _matrix_sources():
    # Inspect the optional distribution without importing its CUDA decorators
    # into the capture or inference process. Support newer commits where helper modules evolved.
    spec = importlib.util.find_spec("kernels")
    for path in (spec and spec.submodule_search_locations) or ():
        root = Path(path)
        if (root / "matmul.py").is_file():
            files = sorted(p for p in root.glob("matmul*.py") if p.is_file())
            return {p.name: file_hash(p) for p in files}
    return {}


class _ClockUnavailable(RuntimeError):
    """Neither UUID-addressed telemetry source reported the maximum SM clock."""


def _sm_clock(device):
    # CUDA ordinals can be remapped independently of nvidia-smi's device order.
    target = "GPU-" + str(UUID(device["uuid"]))
    try:
        row = subprocess.check_output(
            ["nvidia-smi", "-i", target, "--query-gpu=uuid,clocks.max.sm",
             "--format=csv,noheader,nounits"], text=True, timeout=5, stderr=subprocess.PIPE)
        actual, value = map(str.strip, row.split(","))
        if actual.lower() != target.lower():
            raise RuntimeError(f"SM clock UUID mismatch: expected {target}, received {actual}")
        mhz = int(value)
        if mhz > 0:
            return dict(uuid=target, max_sm_mhz=mhz, source="nvidia-smi")
        reason = f"invalid SM clock {value}"
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        reason = str(exc)

    try:
        import pynvml as nvml
    except (ImportError, OSError) as exc:
        raise _ClockUnavailable(f"{target}: {reason}; pynvml unavailable") from exc
    try:
        nvml.nvmlInit()
        try:
            handle = nvml.nvmlDeviceGetHandleByUUID(target.encode("ascii"))
            mhz = nvml.nvmlDeviceGetMaxClockInfo(handle, nvml.NVML_CLOCK_SM)
        finally:
            nvml.nvmlShutdown()
    except (nvml.NVMLError, OSError) as exc:
        raise _ClockUnavailable(f"{target}: {reason}; NVML: {exc}") from exc
    if mhz <= 0:
        raise _ClockUnavailable(f"{target}: {reason}; invalid NVML SM clock {mhz}")
    return dict(uuid=target, max_sm_mhz=mhz, source="nvml")


def probe(device, options):
    try:
        version = importlib.metadata.version("triton")
    except importlib.metadata.PackageNotFoundError:
        return dict(available=False, reason="no triton package")
    sources = _matrix_sources()
    telemetry = {}
    if device and sources:
        try:
            telemetry = _sm_clock(device)
        except RuntimeError as exc:
            telemetry["reason"] = f"{type(exc).__name__}: {exc}"[:300]
    from .. import policy
    modes = {(f"{p}.{ph}" if p else ph): opts.get("pruning", "auto")
             for p, ph, opts in policy.variants(options)}
    pruning = next(iter(modes.values())) if len(set(modes.values())) == 1 else modes
    return dict(available=True, families=["matrix", "amax", "scale", "quantize", "pack"], version=version,
                matrix_precisions=["BF16", "INT8", "FP8"] if sources else [],
                matrix_gap=None if sources else "triton-lang/kernels missing",
                gemm="triton-lang/kernels" if sources else None,
                pruning=pruning, cost_model_telemetry=telemetry,
                upstream_sha256=sources, quantization="project_template")


def validate_options(options):
    if options.get("expand_configs") and options.get("pruning", "auto") != "early_only":
        raise ValueError("expanded Triton requires early_only")


def _expanded_configs(configs, survivors, op):
    """Keep the upstream stage/resource choices and the original atomic pre-hooks."""
    def tile(c):
        return (*(c.kwargs[k] for k in ("BLOCK_M", "BLOCK_N", "BLOCK_K")), c.num_warps, c.num_stages)

    def grouped(c, group=8):
        cfg = copy(c)
        cfg.kwargs = dict(c.kwargs, GROUP_M=group)
        return cfg

    allowed, native_splits = set(), set()
    for c in survivors:
        shape = tile(c)
        if c.kwargs["SPLIT_K"] != 1:
            native_splits.add((shape, c.kwargs["SPLIT_K"]))
            yield grouped(c)
            continue
        bm, bn, *_ = shape
        allowed.add(shape)
        gm, gn = math.ceil(op["m"] / bm), math.ceil(op["n"] / bn)
        widths = set()
        for group in (8, 1, 2, 4, 16):
            width = min(gm, group) if gn > 1 else 1
            if width not in widths:
                widths.add(width)
                yield grouped(c, group)
    if (op["precision"], op["output"]["dtype"]) in (("FP8", "float32"), ("INT8", "int32")):
        for c in configs:
            split, shape = c.kwargs["SPLIT_K"], tile(c)
            if (split in (2, 4, 8, 16) and c.pre_hook and shape in allowed
                    and (shape, split) not in native_splits and (split - 1) * c.kwargs["BLOCK_K"] < op["k"]):
                yield grouped(c)


def _matrix_tuner(kernel, pruning, expand=None):
    if pruning == "upstream":
        return kernel, "P0"
    # Only for an explicit request or a confirmed performance-model gap.
    # Preserve the upstream JIT, heuristics, configurations and resource pruning.
    # Triton still owns all timing and selection. No mutated global decorator.
    import triton
    if (pruning != "early_only" or not getattr(kernel, "keys", None)
            or not getattr(kernel, "early_config_prune", None)
            or any(getattr(kernel, name, False) for name in (
                "user_defined_pre_hook", "user_defined_post_hook", "reset_to_zero", "restore_value"))):
        raise Unsupported("cannot retain this upstream autotuner's hooks in early_only mode")
    prune = kernel.early_config_prune
    if expand is not None:
        def prune(configs, named_args, **kwargs):
            survivors = kernel.early_config_prune(configs, named_args, **kwargs)
            return list(_expanded_configs(configs, survivors, expand))
    tune = triton.autotune(configs=kernel.configs, key=kernel.keys,
                           prune_configs_by={"early_config_prune": prune})
    return tune(kernel.fn), "P1"


@contextmanager
def _clock_input(model, ctx, fast):
    # The isolated discovery worker owns this import. Bind only the I/O name
    # used by the upstream cached clock getter, never triton.testing or the tuner.
    original = model.nvsmi
    clear = model.get_clock_rate_in_khz.cache_clear

    def query(attrs):
        if list(attrs) != ["clocks.max.sm"]:
            raise Unsupported(f"unrecognized Triton telemetry request: {attrs}")
        clock = _sm_clock(ctx.device)
        ctx.record("triton_clock", adapter="host_uuid", fast_accum=fast, **clock)
        return [clock["max_sm_mhz"]]

    clear()
    model.nvsmi = query
    try:
        yield
    finally:
        model.nvsmi = original
        clear()


def _model_gap(exc, model):
    if isinstance(exc, _ClockUnavailable):
        return str(exc)
    # Only identify failures at their upstream source, never by message alone.
    tb = exc.__traceback__
    while tb.tb_next:
        tb = tb.tb_next

    def origin(name):
        return tb.tb_frame.f_code is getattr(getattr(model, name, None), "__code__", None)

    if str(exc) == "dtype not supported" and (
            origin("get_max_tensorcore_tflops") or origin("get_max_simd_tflops")):
        return str(exc)
    if isinstance(exc, KeyError) and origin("get_dram_gbps") and exc.args in (
            ("mem_clock_rate",), ("mem_bus_width",)):
        return f"missing DRAM property {exc}"
    # The estimator also divides by compute throughput. Only on failure,
    # confirm zero bandwidth via Triton's own current-device query.
    if isinstance(exc, ZeroDivisionError) and origin("estimate_matmul_time") and model.get_dram_gbps() == 0:
        return "zero DRAM bandwidth"


class _LaunchAttr(C.Structure):
    _fields_ = [("id", C.c_int), ("pad", C.c_char * 4),
                ("cx", C.c_uint), ("cy", C.c_uint), ("cz", C.c_uint),
                ("rest", C.c_char * 52)]


class _LaunchConfig(C.Structure):
    _fields_ = [("gx", C.c_uint), ("gy", C.c_uint), ("gz", C.c_uint),
                ("bx", C.c_uint), ("by", C.c_uint), ("bz", C.c_uint),
                ("shared", C.c_uint), ("stream", P), ("attrs", P), ("num_attrs", C.c_uint)]


def _kernel_arg_names(kernel):
    """Read parameter names across Autotuner -> Heuristics -> JITFunction stacks."""
    names = getattr(kernel, "arg_names", None)
    if names is not None:
        return set(names)
    fn = kernel
    while hasattr(fn, "fn"):
        fn = fn.fn
        names = getattr(fn, "arg_names", None)
        if names is not None:
            return set(names)
    return set(inspect.signature(fn).parameters) if callable(fn) else set()


def _matrix_kwargs(kernel, op, fast, sms):
    import triton.language as tl
    integer = op["precision"] == "INT8"
    fp8 = op["precision"] == "FP8"
    names = _kernel_arg_names(kernel)
    tuned = {k for cfg in getattr(kernel, "configs", ()) for k in getattr(cfg, "kwargs", ())}
    candidates = dict(
        acc_dtype=tl.int32 if integer else tl.float32,
        input_precision=None,
        fp8_fast_accum=fast if fp8 else True,
        FAST_ACCUM=fast if fp8 else True,
        GROUP_M=8,
        GROUP_SIZE_M=8,
        NUM_SMS=sms,
        AB_DTYPE=None if fp8 else tl.int8 if integer else tl.bfloat16,
    )
    return {k: v for k, v in candidates.items() if k in names and k not in tuned}


def _supports_fast_flag():
    module = importlib.import_module("kernels.matmul")
    return bool({"fp8_fast_accum", "FAST_ACCUM"} & _kernel_arg_names(module._kernel))


def _scratch_layout(grid, num_ctas, meta):
    """Conservative per-CTA scratch capacity (grid * num_ctas * size) plus worst-case alignment padding."""
    total_ctas = math.prod(grid) * num_ctas
    g_per_cta = int(getattr(meta, "global_scratch_size", 0) or 0)
    p_per_cta = int(getattr(meta, "profile_scratch_size", 0) or 0)
    g_align = max(int(getattr(meta, "global_scratch_align", 128) or 128), 1)
    p_align = max(int(getattr(meta, "profile_scratch_align", 128) or 128), 1)
    g_bytes = total_ctas * g_per_cta
    p_bytes = total_ctas * p_per_cta
    workspace = ((g_bytes + g_align - 1) if g_bytes else 0) + ((p_bytes + p_align - 1) if p_bytes else 0)
    return dict(workspace=workspace, global_bytes=g_bytes, profile_bytes=p_bytes,
                per_cta_global=g_per_cta, per_cta_profile=p_per_cta,
                global_align=g_align, profile_align=p_align)


def _install_tune_allocator(limit_bytes):
    import torch
    import triton
    if not hasattr(triton, "set_allocator"):
        return

    def allocate(size, alignment, stream):
        if limit_bytes and size > limit_bytes:
            raise RuntimeError("Triton scratch exceeds workspace")
        pad = max(0, (alignment or 1) - 1)
        buf = torch.empty(size + pad, device="cuda", dtype=torch.uint8)
        if alignment and buf.data_ptr() % alignment:
            off = alignment - (buf.data_ptr() % alignment)
            buf = buf[off:off + size]
        elif pad:
            buf = buf[:size]
        return buf

    triton.set_allocator(allocate)


def _search_matrix(entry, ctx, fast, launch, expand=None):
    mode = ctx.options.get("pruning", "auto")
    sources = _matrix_sources()

    def attempt(pruning):
        kernel, level = _matrix_tuner(entry, pruning, expand) if expand else _matrix_tuner(entry, pruning)
        program = launch(kernel)
        ctx.record("native", entry="kernels.matmul._kernel", fast_accum=fast, level=level,
                   pruning=pruning, upstream_sha256=sources, offered=len(kernel.configs),
                   early_prune=getattr(kernel.early_config_prune, "__name__", None),
                   performance_model=getattr(kernel.perf_model, "__name__", None),
                   top_k=kernel.configs_top_k if kernel.perf_model else None, observations="ranked")
        return program, kernel, level

    if mode != "early_only":
        if entry.perf_model is None:
            return attempt("upstream")
        model = importlib.import_module("kernels.matmul_perf_model")
        try:
            with _clock_input(model, ctx, fast):
                return attempt("upstream")
        except (RuntimeError, KeyError, ZeroDivisionError) as exc:
            reason = _model_gap(exc, model) if mode == "auto" else None
            if not reason:
                raise
            ctx.record("capability_gap", fast_accum=fast, pruning="early_only",
                       reason=f"upstream performance model: {reason}"[:500])
    return attempt("early_only")


def _upstream(op, a, w, out, ctx, fast):
    # Use the whole decorated entry from triton-lang/kernels. Its Python
    # matmul() wrapper returns only C and discards the compiled program.
    module = importlib.import_module("kernels.matmul")
    if fast:
        # The upstream M/N/K cache key omits accumulation. Use a fresh
        # decorated entry for the second mode, never change its search state.
        module = importlib.reload(module)
    _install_tune_allocator(op.get("workspace"))
    m, n, k = op["m"], op["n"], op["k"]
    scalars = [m, n, k, *a.stride(), *w.T.stride(), *out.stride()]
    kwargs = _matrix_kwargs(module._kernel, op, fast, ctx.device.get("sms", 1))

    expand = op if ctx.options.get("expand_configs") else None
    if expand and "GROUP_M" not in kwargs:
        ctx.record("capability_gap", reason="upstream GEMM has no tunable GROUP_M")
        expand = None
    if expand:
        kwargs.pop("GROUP_M")

    def grid(meta):
        bm = meta.get("BLOCK_M", meta.get("BLOCK_SIZE_M"))
        bn = meta.get("BLOCK_N", meta.get("BLOCK_SIZE_N"))
        tiles = math.ceil(m / bm) * math.ceil(n / bn)
        if "NUM_SMS" in kwargs and "SPLIT_K" not in meta:
            return (min(kwargs["NUM_SMS"], tiles),)
        return (tiles, meta.get("SPLIT_K", 1))

    program, kernel, level = _search_matrix(
        module._kernel, ctx, fast, lambda tuner: tuner[grid](a, w.T, out, *scalars, **kwargs), expand)
    yield from _ranked(kernel, program, grid, (a, w.T, out, *scalars), kwargs, scalars, level, ctx)


def _ranked(tuner, winner, grid, args, kwargs, scalars, level, ctx):
    """Reuse the tuner's order and retrieve cached programs without benchmarking again."""
    timings = getattr(tuner, "configs_timings", {})
    if not timings:
        best = tuner.best_config
        yield winner, best, grid(best.kwargs), scalars, level, None
        return

    def valid(value):
        series = value if isinstance(value, (list, tuple)) else (value,)
        return bool(series) and all(0 < ms < math.inf for ms in series)

    ranked = sorted((c for c in timings if valid(timings[c])), key=timings.get)
    ctx.record("triton_timings", attempted=len(timings), valid=len(ranked))
    for rank, config in enumerate(ranked, 1):
        try:
            program = winner if config == tuner.best_config else tuner.fn.run(
                *args, **kwargs, **config.all_kwargs(), grid=grid, warmup=True)
            dims = grid(config.kwargs)
        except Exception as exc:
            ctx.record("compile_failure", rank=rank, reason=str(exc)[:500])
            continue
        times = timings[config]
        ms = times[0] if isinstance(times, (list, tuple)) else times
        yield program, config, dims, scalars, level, float(ms)


def _template(op, args, out, ctx, reciprocal):
    from ._triton_ops import make_quant_kernels
    m, k = op["m"], op["k"]
    family, p = op["family"], op["precision"]
    triton, amax, scale, quantize, pack = make_quant_kernels()
    limit = 127 if p == "INT8" else 7
    kernel, axis, count, constants = {
        "amax": (amax, "ROWS", m, dict(M=m, K=k, COLS=triton.next_power_of_2(k))),
        "scale": (scale, "BLOCK", m, dict(M=m, LIMIT=limit, MULTIPLY_RECIPROCAL=reciprocal)),
        "quantize": (quantize, "BLOCK", m*k, dict(COUNT=m*k, K=k, LIMIT=limit, SCALAR=False)),
        "pack": (pack, "BLOCK", m*k//2, dict(COUNT=m*k//2)),
    }[family]
    sizes = (1, 2, 4) if axis == "ROWS" else (128, 256, 512, 1024)
    configs = [triton.Config({axis: size}, num_warps=w) for size in sizes for w in (4, 8)]
    origin = "project integer quantization"

    def grid(meta):
        return (math.ceil(count / meta[axis]),)
    tuner = triton.autotune(configs=configs, key=[])(kernel)
    program = tuner[grid](*args, out, **constants)
    ctx.record("native", entry="triton.autotune", level="P2", template=family, config_source=origin,
               offered=len(configs), observations="ranked")
    yield from _ranked(tuner, program, grid, (*args, out), constants, [], "P2", ctx)


def _abi(ptx, pointers, scalars):
    """Triton can specialize integer 1 away and append scratch pointers."""
    params = ptx.split(".entry ", 1)[1].split("(", 1)[1].split(")", 1)[0]
    widths = [int(n) for n in re.findall(r"\.param\s+\.[bus](\d+)", params)]
    if len(widths) != params.count(".param"):
        raise Unsupported("unknown Triton parameter type")
    for values in (scalars, [v for v in scalars if v != 1]):
        base = [64] * pointers + [32] * len(values)
        if widths[:len(base)] == base and widths[len(base):] in ([], [64], [64, 64]):
            return values, len(widths) - len(base)
    raise Unsupported("no exact CUDA launch ABI for this Triton version")


def _exec_signature(candidate):
    cfg = candidate.config
    return (candidate.files, cfg["entry"], tuple(cfg["grid"]), cfg["threads"], cfg["shared"],
            tuple(cfg["scalars"]), tuple(cfg.get("cluster", [1, 1, 1])), candidate.workspace,
            cfg.get("constants", {}).get("SPLIT_K", 1) > 1, cfg.get("nulls", 0))


def tune(op, args, ctx):
    import torch
    from .host import raw_output

    matrix = op["family"] == "matrix"
    precision = op["precision"]
    if precision not in (("BF16", "INT8", "FP8") if matrix else ("INT4", "INT8")):
        raise Unsupported("no matching Triton template for this encoding")
    if matrix and not _matrix_sources():
        raise Unsupported("missing upstream Triton matrix template for this encoding")
    shape, dtype = output_spec(op)
    out = raw_output(op) if matrix else torch.empty(shape, dtype=getattr(torch, dtype), device="cuda")
    reciprocal = op["rounding"] == "mul_fp32_reciprocal" if op["family"] == "scale" else None
    both = matrix and precision == "FP8" and op.get("allow_fp8_fast_accum")
    seen = set()
    for fast in ([False, True] if both else [False]):
        try:
            if fast and not _supports_fast_flag():
                ctx.record("capability_gap", fast_accum=True, reason="no upstream FastAccum parameter")
                continue
            results = (_upstream(op, *args, out, ctx, fast) if matrix else
                       _template(op, args, out, ctx, reciprocal))
            for rank, result in enumerate(results, 1):
                if precision == "BF16" and result[1].kwargs.get("SPLIT_K", 1) != 1:
                    ctx.record("skipped", rank=rank, reason="atomic BF16 would round partial sums")
                    continue
                try:
                    cand = _export(op, args, ctx, fast, reciprocal, *result)
                except Unsupported as exc:
                    ctx.record("unbound", rank=rank, fast_accum=fast, reason=str(exc))
                    continue
                signature = _exec_signature(cand)
                if signature in seen:
                    ctx.record("pruning", duplicate_fp8_mode=fast, rank=rank)
                    continue
                seen.add(signature)
                yield cand
        except Exception as exc:
            if not both:
                raise
            ctx.record("mode_error", fast_accum=fast, reason=str(exc)[:500])


def _export(op, args, ctx, fast, reciprocal, program, best, grid, scalars, level, ms=None):
    source = "upstream" if op["family"] == "matrix" else "project_template"
    meta = program.metadata
    if (meta.num_warps * ctx.device["warp"] > ctx.device["threads"]
            or meta.shared > max(ctx.device["smem_static"], ctx.device["smem_optin"])):
        raise Unsupported("compiled launch exceeds the device thread or shared-memory limit")
    num_ctas = int(getattr(meta, "num_ctas", 1) or 1)
    cluster = list(getattr(meta, "cluster_dims", None) or (num_ctas, 1, 1))[:3]
    if len(cluster) != 3 or math.prod(cluster) != num_ctas:
        raise Unsupported("inconsistent Triton cluster dimensions")
    values, nulls = _abi(program.asm["ptx"], len(args) + 1, scalars)
    scratch = _scratch_layout(grid, num_ctas, meta)
    needed_ptrs = 2 if scratch["profile_bytes"] else int(bool(scratch["global_bytes"]))
    if needed_ptrs > nulls:
        raise Unsupported("Triton PTX lacks scratch pointer slots for requested compiler scratch")
    if scratch["workspace"] > op["workspace"]:
        raise Unsupported("Triton compiler scratch exceeds workspace")
    blob = program.asm["cubin"]
    cubin_sha = sha256(blob).hexdigest()
    rel = "artifacts/" + cubin_sha + ".cubin"
    path = ctx.root / rel
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(blob)
    cfg = dict(entry=program.name, grid=list(grid), threads=meta.num_warps * ctx.device["warp"],
               level=level, shared=meta.shared, scalars=values, nulls=nulls,
               constants=dict(best.kwargs), stages=best.num_stages, warps=best.num_warps)
    if num_ctas > 1:
        cfg["cluster"] = cluster
    if scratch["global_bytes"] or scratch["profile_bytes"]:
        cfg.update(global_scratch=scratch["global_bytes"], profile_scratch=scratch["profile_bytes"],
                   per_cta_global_scratch=scratch["per_cta_global"], per_cta_profile_scratch=scratch["per_cta_profile"],
                   global_align=scratch["global_align"], profile_align=scratch["profile_align"])
    if reciprocal is not None:
        cfg["multiply_reciprocal"] = reciprocal
    if fast:
        cfg["fast_accum"] = True
    if op["family"] == "matrix" and ctx.options.get("expand_configs") and (
            best.kwargs.get("GROUP_M", 8) != 8 or best.kwargs.get("SPLIT_K", 1) > 1):
        source = "official_template"
    return Candidate("triton", source, cfg, (rel,), scratch["workspace"], ms)


def load(op, candidate, ctx):
    """CUDA driver only. Neither Triton nor a compiler is imported at deployment."""
    import torch
    from .host import raw_output

    lib = driver()
    cfg = candidate.config
    cluster = cfg.get("cluster", [1, 1, 1])
    use_cluster = math.prod(cluster) > 1
    if use_cluster and not hasattr(lib, "cuLaunchKernelEx"):
        raise Unsupported("CUDA driver lacks cuLaunchKernelEx for cluster launch")
    mod, kernel = P(), P()

    def check(rc):
        if rc:
            raise RuntimeError(f"CUDA driver status {rc}")

    check(lib.cuModuleLoad(C.byref(mod), bytes(ctx.root / candidate.files[0])))
    check(lib.cuModuleGetFunction(C.byref(kernel), mod, cfg["entry"].encode()))
    if cfg["shared"] > ctx.device["smem_static"]:
        check(lib.cuFuncSetAttribute(kernel, 8, cfg["shared"]))
    if math.prod(cluster) > 8:
        check(lib.cuFuncSetAttribute(kernel, 14, 1))
    launch = (function(lib, "cuLaunchKernelEx", P, P, P, P) if use_cluster
              else function(lib, "cuLaunchKernel", P, *([C.c_uint] * 7), P, P, P))
    dimensions = [*cfg["grid"], 1, 1][:3]
    shape, dtype = output_spec(op)
    scratch = torch.empty(candidate.workspace, dtype=torch.uint8, device="cuda") if candidate.workspace else None
    g_bytes, p_bytes = cfg.get("global_scratch", 0), cfg.get("profile_scratch", 0)
    g_align, p_align = cfg.get("global_align", 128), cfg.get("profile_align", 128)
    g_ptr = p_ptr = None
    if scratch is not None and (g_bytes or p_bytes):
        raw_base = base = scratch.data_ptr()
        if g_bytes:
            if base % g_align:
                base += g_align - (base % g_align)
            g_ptr = base
            base += g_bytes
        if p_bytes:
            if base % p_align:
                base += p_align - (base % p_align)
            p_ptr = base
            base += p_bytes
        if base - raw_base > candidate.workspace:
            raise RuntimeError("aligned Triton scratch exceeds frozen workspace")

    def run(*args):
        out = raw_output(op) if op["family"] == "matrix" else torch.empty(
            shape, dtype=getattr(torch, dtype), device="cuda")
        if cfg["constants"].get("SPLIT_K", 1) > 1:
            out.zero_()  # Same C initialization as the official split-K pre-hook.
        params = [P(t.data_ptr()) for t in (*args, out)] + [I(n) for n in cfg["scalars"]]
        extra = []
        if cfg["nulls"] >= 1:
            extra.append(P(g_ptr) if g_ptr is not None else P())
        if cfg["nulls"] >= 2:
            extra.append(P(p_ptr) if p_ptr is not None else P())
        extra.extend(P() for _ in range(max(0, cfg["nulls"] - len(extra))))
        params.extend(extra)
        pointers = (P * len(params))(*(C.addressof(arg) for arg in params))
        if use_cluster:
            attr = _LaunchAttr()
            attr.id = 4  # CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
            attr.cx, attr.cy, attr.cz = cluster
            lcfg = _LaunchConfig(dimensions[0] * cluster[0], dimensions[1] * cluster[1], dimensions[2] * cluster[2],
                                 cfg["threads"], 1, 1, cfg["shared"], stream(), C.addressof(attr), 1)
            check(launch(C.byref(lcfg), kernel, pointers, None))
        else:
            check(launch(kernel, *dimensions, cfg["threads"], 1, 1, cfg["shared"], stream(), pointers, None))
        return out
    run.workspace = scratch
    weakref.finalize(run, lib.cuModuleUnload, mod)
    return run
