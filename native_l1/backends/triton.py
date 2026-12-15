"""Run the decorated upstream GEMM as a unit, or autotune a named project template."""
import ctypes as C
from hashlib import sha256
import importlib
import importlib.metadata
import importlib.util
import math
from pathlib import Path
import re
import weakref

from . import Candidate, Unsupported
from .host import I, P, function, stream
from ..contracts import output_spec, file_hash
from ..hardware import driver

OPTIONS = {"pruning": lambda v: v in ("upstream", "early_only")}


def _matrix_sources():
    # Inspect the optional distribution without importing its CUDA decorators
    # into the capture or inference process.
    spec = importlib.util.find_spec("kernels")
    for path in (spec and spec.submodule_search_locations) or ():
        files = [Path(path) / name for name in ("matmul.py", "matmul_perf_model.py")]
        if all(p.is_file() for p in files):
            return {p.name: file_hash(p) for p in files}
    return {}


def probe(device, options):
    try:
        version = importlib.metadata.version("triton")
    except importlib.metadata.PackageNotFoundError:
        return dict(available=False, reason="no triton package")
    sources = _matrix_sources()
    telemetry = {}
    if device and sources:
        # Inspect the same optional input used by the upstream performance
        # model. A failed query is evidence for the agent, never a mode switch.
        try:
            from triton.testing import nvsmi
            telemetry["max_sm_mhz"] = nvsmi(["clocks.max.sm"])[0]
        except Exception as exc:
            telemetry["reason"] = f"{type(exc).__name__}: {exc}"[:300]
    return dict(available=True, families=["matrix", "amax", "scale", "quantize", "pack"], version=version,
                matrix_precisions=["BF16", "INT8"] if sources else [],
                matrix_gap=None if sources else "triton-lang/kernels missing",
                gemm="triton-lang/kernels" if sources else None,
                pruning=options.get("pruning", "upstream"), cost_model_telemetry=telemetry,
                upstream_sha256=sources, quantization="project_template")


def _matrix_tuner(kernel, pruning):
    if pruning == "upstream":
        return kernel, "P0"
    # Explicit alternative for environments without cost-model telemetry.
    # Preserve the upstream JIT, heuristics, configurations and resource pruning.
    # Triton still owns all timing and selection. No mutated global decorator.
    import triton
    if (pruning != "early_only" or not getattr(kernel, "keys", None)
            or not getattr(kernel, "early_config_prune", None)
            or any(getattr(kernel, name, False) for name in (
                "user_defined_pre_hook", "user_defined_post_hook", "reset_to_zero", "restore_value"))):
        raise Unsupported("cannot retain this upstream autotuner's hooks in early_only mode")
    tune = triton.autotune(configs=kernel.configs, key=kernel.keys,
                           prune_configs_by={"early_config_prune": kernel.early_config_prune})
    return tune(kernel.fn), "P1"


def _upstream(op, a, w, out, ctx):
    # Use the whole decorated entry from triton-lang/kernels. Its Python
    # matmul() wrapper returns only C and discards the compiled program.
    import triton.language as tl

    module = importlib.import_module("kernels.matmul")
    kernel, level = _matrix_tuner(module._kernel, ctx.options.get("pruning", "upstream"))
    m, n, k = op["m"], op["n"], op["k"]
    scalars = [m, n, k, *a.stride(), *w.T.stride(), *out.stride()]
    integer = op["precision"] == "INT8"

    def grid(meta):
        return (math.ceil(m / meta["BLOCK_M"]) * math.ceil(n / meta["BLOCK_N"]), meta["SPLIT_K"])

    ctx.record("native", entry="kernels.matmul._kernel", level=level, upstream_sha256=_matrix_sources(),
               offered=len(kernel.configs), early_prune=kernel.early_config_prune.__name__,
               performance_model=getattr(kernel.perf_model, "__name__", None),
               top_k=kernel.configs_top_k if kernel.perf_model else None, observations="winner")
    program = kernel[grid](a, w.T, out, *scalars, acc_dtype=tl.int32 if integer else tl.float32,
                           input_precision=None, fp8_fast_accum=True, GROUP_M=8,
                           AB_DTYPE=tl.int8 if integer else tl.bfloat16)
    winner = kernel.best_config
    timings = getattr(kernel, "configs_timings", {})
    if timings:
        def valid(value):
            series = value if isinstance(value, (list, tuple)) else (value,)
            return bool(series) and all(0 < ms < math.inf for ms in series)
        ctx.record("triton_timings", attempted=len(timings), valid=sum(map(valid, timings.values())))
        if winner not in timings or not valid(timings[winner]):
            raise Unsupported("winner lacks positive finite Triton timings")
    if not integer and winner.kwargs["SPLIT_K"] != 1:
        raise Unsupported("atomic BF16 output would round intermediate sums")
    return program, winner, grid(winner.kwargs), scalars, level


# CUDA configs published in triton/v3.3.1/python/tutorials/03-matrix-multiplication.py.
# Each tuple is (BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, num_stages, num_warps).
TUTORIAL = (
    (128, 256, 64, 3, 8), (64, 256, 32, 4, 4), (128, 128, 32, 4, 4), (128, 64, 32, 4, 4),
    (64, 128, 32, 4, 4), (128, 32, 32, 4, 4), (64, 32, 32, 5, 2), (32, 64, 32, 5, 2),
    (128, 256, 128, 3, 8), (256, 128, 128, 3, 8), (256, 64, 128, 4, 4), (64, 256, 128, 4, 4),
    (128, 128, 128, 4, 4), (128, 64, 64, 4, 4), (64, 128, 64, 4, 4), (128, 32, 64, 4, 4),
)


def _template(op, args, out, ctx):
    from ._triton_ops import make_quant_kernels, make_triton_kernel

    m, n, k = op["m"], op["n"], op["k"]
    family, p = op["family"], op["precision"]
    if family == "matrix":
        triton, kernel = make_triton_kernel()
        configs = [triton.Config(dict(BM=bm, BN=bn, BK=bk, GROUP=8), num_stages=s, num_warps=w)
                   for bm, bn, bk, s, w in TUTORIAL]
        constants = dict(M=m, N=n, K=k, LDA=k, LDW=k, LDC=n, INTEGER=p == "INT8", PERSISTENT=0)
        origin = "Triton 3.3.1 tutorial 03 CUDA"

        def grid(meta):
            return (math.ceil(m / meta["BM"]) * math.ceil(n / meta["BN"]),)
    else:
        triton, amax, scale, quantize, pack = make_quant_kernels()
        limit = 127 if p == "INT8" else 7
        kernel, axis, count, constants = {
            "amax": (amax, "ROWS", m, dict(M=m, K=k, COLS=triton.next_power_of_2(k))),
            "scale": (scale, "BLOCK", m, dict(M=m, LIMIT=limit, MULTIPLY_RECIPROCAL=True)),
            "quantize": (quantize, "BLOCK", m*k, dict(COUNT=m*k, K=k, LIMIT=limit, SCALAR=False)),
            "pack": (pack, "BLOCK", m*k//2, dict(COUNT=m*k//2)),
        }[family]
        sizes = (1, 2, 4) if axis == "ROWS" else (128, 256, 512, 1024)
        configs = [triton.Config({axis: size}, num_warps=w) for size in sizes for w in (4, 8)]
        origin = "project qagent/backends/quant.py"

        def grid(meta):
            return (math.ceil(count / meta[axis]),)
    ctx.record("native", entry="triton.autotune", level="P2", template=family, config_source=origin,
               offered=len(configs), observations="winner")
    tuner = triton.autotune(configs=configs, key=[])(kernel)
    program = tuner[grid](*args, out, **constants)
    return program, tuner.best_config, grid(tuner.best_config.kwargs), []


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


def tune(op, args, ctx):
    import torch
    from .host import raw_output

    matrix = op["family"] == "matrix"
    if op["precision"] not in ("BF16", "INT8", "INT4", "FP8") or (
            matrix and op["precision"] == "INT4") or (not matrix and op["precision"] == "FP8"):
        raise Unsupported("no matching Triton template for this encoding")
    shape, dtype = output_spec(op)
    out = raw_output(op) if matrix else torch.empty(shape, dtype=getattr(torch, dtype), device="cuda")
    if matrix:
        if op["precision"] not in ("BF16", "INT8") or not _matrix_sources():
            raise Unsupported("missing upstream Triton matrix template for this encoding")
        program, best, grid, scalars, level = _upstream(op, *args, out, ctx)
        source = "upstream"
    else:
        program, best, grid, scalars = _template(op, args, out, ctx)
        source, level = "project_template", "P2"
    meta = program.metadata
    if (meta.num_warps * ctx.device["warp"] > ctx.device["threads"]
            or meta.shared > max(ctx.device["smem_static"], ctx.device["smem_optin"])):
        raise Unsupported("compiled launch exceeds the device thread or shared-memory limit")
    if meta.num_ctas != 1 or any(getattr(meta, x, 0) for x in ("global_scratch_size", "profile_scratch_size")):
        raise Unsupported("winner requires a cluster or nonzero compiler scratch")
    values, nulls = _abi(program.asm["ptx"], len(args)+1, scalars)
    blob = program.asm["cubin"]
    rel = "artifacts/" + sha256(blob).hexdigest() + ".cubin"
    path = ctx.root / rel
    if not path.exists():
        path.write_bytes(blob)
    cfg = dict(entry=program.name, grid=list(grid), threads=meta.num_warps * ctx.device["warp"],
               level=level,
               shared=meta.shared, scalars=values, nulls=nulls, constants=best.kwargs,
               stages=best.num_stages, warps=best.num_warps)
    yield Candidate("triton", source, cfg, (rel,))


def load(op, candidate, ctx):
    """CUDA driver only. Neither Triton nor a compiler is imported at deployment."""
    import torch
    from .host import raw_output

    lib = driver()
    cfg = candidate.config
    mod, kernel = P(), P()

    def check(rc):
        if rc:
            raise RuntimeError(f"CUDA driver status {rc}")

    check(lib.cuModuleLoad(C.byref(mod), bytes(ctx.root / candidate.files[0])))
    check(lib.cuModuleGetFunction(C.byref(kernel), mod, cfg["entry"].encode()))
    if cfg["shared"] > ctx.device["smem_static"]:
        check(lib.cuFuncSetAttribute(kernel, 8, cfg["shared"]))
    launch = function(lib, "cuLaunchKernel", P, *([C.c_uint] * 7), P, P, P)
    dimensions = [*cfg["grid"], 1, 1][:3]
    shape, dtype = output_spec(op)

    def run(*args):
        out = raw_output(op) if op["family"] == "matrix" else torch.empty(
            shape, dtype=getattr(torch, dtype), device="cuda")
        if cfg["constants"].get("SPLIT_K", 1) > 1:
            out.zero_()  # Same C initialization as the official split-K pre-hook.
        params = [P(t.data_ptr()) for t in (*args, out)] + [I(n) for n in cfg["scalars"]]
        params.extend(P() for _ in range(cfg["nulls"]))
        pointers = (P * len(params))(*(C.addressof(arg) for arg in params))
        check(launch(kernel, *dimensions, cfg["threads"], 1, 1, cfg["shared"], stream(), pointers, None))
        return out
    weakref.finalize(run, lib.cuModuleUnload, mod)
    return run
