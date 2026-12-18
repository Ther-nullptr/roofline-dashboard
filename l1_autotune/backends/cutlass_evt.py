"""P1. CUTLASS Python supplies the full visitor, registry and device entry."""
import ctypes as C
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from hashlib import sha256
from importlib.util import find_spec
from itertools import chain
import math
import os
from pathlib import Path
import re
from string import Template
import subprocess
import sys

from . import Candidate, Unsupported, nvmmh
from .cutlass_build import universal_entries, variants
from .host import I, P, U, build, cutlass, function, stream, nvcc_path
from ..contracts import file_hash
from ..policy import positive, series


OPTIONS = {"build_jobs": positive, "nvmmh": lambda v: type(v) is bool,
           "schedule_extensions": lambda v: type(v) is bool,
           "stream_k_splits": lambda v: series(v, positive) and 1 in v,
           "profiler_warmup": positive, "profiler_iterations": positive}


def _python_source():
    if os.getenv("L1_CUTLASS"):
        source = str(cutlass() / "python")
        if source not in sys.path:
            sys.path.insert(0, source)


def _package():
    # Keep the Python frontend and generator from the selected source tree together.
    if os.getenv("L1_CUTLASS"):
        for name in ("cutlass_cppgen", "cutlass"):
            if (cutlass() / "python" / name / "__init__.py").is_file():
                return name
    return "cutlass_cppgen" if find_spec("cutlass_cppgen") else "cutlass"


def probe(device, options):
    _python_source()
    missing = [name for name in (_package(), "cutlass_library", "cuda") if not find_spec(name)]
    if not os.getenv("L1_CUTLASS"):
        missing.append("L1_CUTLASS")
    info = dict(python_package=_package(), nvmmh_version=nvmmh.version(), available=not missing, families=["matrix"], matrix_precisions=["INT8", "INT4", "FP8"],
                level="P1", method="CUTLASS Python EVT + CUDAEventProfiler",
                reason="missing " + ", ".join(missing) if missing else None)
    if not missing:
        path = Path(find_spec("cutlass_library").origin).parent
        info.update(generator=file_hash(path / "generator.py"),
                    version_header=file_hash(cutlass() / "include/cutlass/version.h"))
    return info


def scale_output(accum, scale_a, scale_w):
    D = accum * scale_a * scale_w
    return D


def trace(op, kernel_cc=None):
    api = import_module(_package())
    T, L, Tensor = api.DataType, api.LayoutType, api.Tensor
    p = op["precision"]
    dtype = getattr(T, {"INT8": "s8", "INT4": "s4", "FP8": "e4m3"}[p])
    accumulator = T.f32 if p == "FP8" else T.s32
    plan = api.op.Gemm(kernel_cc=kernel_cc, element_A=dtype, element_B=dtype, element_C=T.f32, element_D=T.bf16,
                       element_accumulator=accumulator, layout_A=L.RowMajor,
                       layout_B=L.ColumnMajor, layout_C=L.RowMajor)

    def spec(element, *shape):
        return Tensor(element=element, shape=shape, layout_tag=L.RowMajor)

    # Avoid flattening a row pointer into a scalar during tracing. Launch uses the real M.
    m, n = max(op["m"], 2), op["n"]
    tensors = dict(accum=spec(accumulator, 1, m, n), scale_a=spec(T.f32, m, 1),
                   scale_w=spec(T.f32, n), D=spec(T.bf16, 1, m, n))
    plan.epilogue_visitor = api.epilogue.trace(scale_output, tensors, element_compute=T.f32)
    return plan


def operations(op, ctx):
    package = _package()
    td_from_profiler_op = import_module(package + ".utils.datatypes").td_from_profiler_op
    # If the default plan exposes a newer visitor ABI, ask CUTLASS for the
    # architecture of a compatible Universal template, not a fixed SM.
    try:
        plan = trace(op)
        entries = plan.possible_operations.all_operations
    except Exception as exc:
        ctx.record("capability_gap", reason=f"default visitor plan unavailable: {exc}"[:500])
        plan, entries = None, []
    # A Python plan can expose only a subset of the installed generator.
    p, extra = op["precision"], []
    if (not entries or ctx.options.get("schedule_extensions") or
            plan.current_cc != plan.cc or (p == "FP8" and op.get("allow_fp8_fast_accum"))):
        try:
            LayoutType = import_module(package).LayoutType
            gemm = import_module(package + ".backend.gemm_operation")
            version = re.search(r"release (\d+\.\d+)", subprocess.check_output(
                [nvcc_path(), "--version"], text=True))[1]
            extra = list(universal_entries(ctx.device["cc"], version, [p]))
            if not extra:
                ctx.record("capability_gap", reason=f"no matching generated {p} Universal operations")
        except Exception as exc:
            ctx.record("capability_gap", reason=f"{p} generator unavailable: {exc}"[:500])
    if plan is None:
        if not extra:
            raise Unsupported("no compatible CUTLASS visitor plan")
        plan = trace(op, kernel_cc=max(item.arch for item in extra))
    for base, direct in chain(((x, True) for x in extra), ((x, False) for x in entries)):
        base_key = (direct, id(base))
        for item, variant in variants(base, ctx.options.get("schedule_extensions")):
            origin = item.procedural_name()
            fast = "fastaccum" in origin.lower()
            if fast and not op.get("allow_fp8_fast_accum"):
                continue
            try:
                td = td_from_profiler_op(item)
                if direct:
                    operation = gemm.GemmOperationUniversal(
                        arch=item.arch, tile_description=td, A=item.A, B=item.B,
                        C=gemm.TensorDescription(item.C.element, LayoutType.RowMajor, item.C.alignment),
                        epilogue_functor=plan.epilogue_functor, swizzling_functor=item.swizzling_functor)
                else:
                    plan.swizzling_functor = item.swizzling_functor
                    operation = plan.construct(tile_description=td, alignment_A=item.A.alignment,
                                               alignment_B=item.B.alignment)
                geometry = nvmmh.geometry(getattr(td, "warp_count", None),
                                          getattr(td.math_instruction, "instruction_shape", None))
                raw_cluster = list(getattr(td, "cluster_shape", None) or (1, 1, 1))
                yield operation, dict(level="P1", origin=origin, schedule_variant=variant, **geometry,
                                      cluster=list(getattr(td, "cluster_shape", None) or ()),
                                      compile_swizzle=item.swizzling_functor.name, fast_accum=fast,
                                      tile=list(td.threadblock_shape), stages=td.stages,
                                      stream_k=item.swizzling_functor.name == "StreamK",
                                      _base_key=base_key, _raw_cluster=raw_cluster)
            except Exception as exc:
                ctx.record("generation_failure", origin=origin, reason=str(exc)[:500])


def emit(operation):
    rt = operation.rt_module
    body = rt.emit()
    entry, suffix = rt.name(), rt.emitter.operation_suffix
    headers = "".join(f"#include <{h}>\n" for h in dict.fromkeys(rt.emitter.includes))
    if "CollectiveBuilder<" in body and "EpilogueDescriptor" in body:
        return headers + body + f"\n#define EVT_COLLECTIVE 1\n#define EVT_TYPE {entry}{suffix}\n"
    if "DefaultGemmWithVisitor<" not in body or "VisitorAuxStore<" not in body:
        raise Unsupported("unsupported CUTLASS visitor ABI")
    device = Template(rt.KernelTemplate).substitute(operation_name=entry, operation_suffix=suffix)
    return (headers + body + device + f"\n#define EVT_ENTRY {entry}\n#define EVT_TYPE {entry}{suffix}\n"
            f"#define EVT_THREADS {rt.threads}\n")


def compile_binding(ctx, source, key, stream_k):
    root = cutlass()
    header = ctx.root / "artifacts" / (key + ".h")
    header.parent.mkdir(exist_ok=True)
    if not header.exists():
        header.write_text(source)
    if file_hash(header) != key:
        raise ValueError("generated EVT source changed")
    flags = ["--expt-relaxed-constexpr", "-I" + str(root / "include"),
             "-I" + str(root / "tools/util/include"), "-I" + str(header.parent),
             f'-DEVT_GENERATED="{header.name}"', f"-DEVT_STREAM={int(stream_k)}"]
    return build(ctx, "evt_host.cu", flags, cuda=True)


def binding(ctx, op, file, split):
    import torch
    fn = function(C.CDLL(str(ctx.root / file)), "evt_launch", *([I]*5), *([P]*8), I)

    def run(args, scratch=None):
        output = torch.empty((op["m"], op["n"]), dtype=torch.bfloat16, device="cuda")
        size = U(0 if scratch is None else scratch.numel())
        rc = fn(op["m"], op["n"], op["k"], split, ctx.device["sms"],
                *(x.data_ptr() for x in args), output.data_ptr(),
                None if scratch is None else scratch.data_ptr(), C.byref(size), stream(), int(scratch is None))
        if rc:
            raise Unsupported(f"CUTLASS EVT binding status {rc}")
        return size.value if scratch is None else output
    return run


class ProfileCall:
    """CUDAEventProfiler invokes operation.run(arguments) on the default stream."""
    def __init__(self, launch):
        self.launch = launch

    @property
    def operation(self):
        # A stored self-reference would keep the launch's workspace alive until cyclic GC.
        return self

    def run(self, args):
        self.launch(*args)
        return args


def _sources(op, ctx):
    seen, swizzle_seen = set(), set()
    pruned_swizzles = 0
    raw = list(operations(op, ctx))
    # Sort non-variants ahead of schedule variants so P0/base swizzles win equivalence ties.
    raw.sort(key=lambda pair: bool(pair[1].get("schedule_variant")))
    for operation, meta in raw:
        base_key = meta.pop("_base_key", None)
        raw_cluster = meta.pop("_raw_cluster", None)
        match = re.fullmatch(r"identity(\d+)", meta.get("compile_swizzle") or "", re.I)
        tn = meta["tile"][1] if meta.get("tile") and len(meta["tile"]) >= 2 else 0
        if match and tn > 0 and base_key is not None and raw_cluster == [1, 1, 1]:
            eff = nvmmh._extent(int(match[1]), math.ceil(op["n"] / tn))
            token = (base_key, eff, bool(meta.get("fast_accum")))
            if token in swizzle_seen:
                pruned_swizzles += 1
                continue
            swizzle_seen.add(token)
        try:
            source = emit(operation)
            collective = "#define EVT_COLLECTIVE" in source
            if meta["fast_accum"] != ("FastAccum" in source if collective else "OpMultiplyAddFastAccum" in source):
                raise Unsupported("generated visitor changed the accumulation mode")
            if collective and meta["stream_k"]:
                raise Unsupported("legacy Stream-K swizzle incompatible with CollectiveBuilder")
            if not collective and meta["stream_k"] != ("ThreadblockSwizzleStreamK" in source):
                raise Unsupported("generated visitor changed the schedule")
            key = sha256(source.encode()).hexdigest()
            if key not in seen:
                seen.add(key)
                yield source, dict(meta, generated_sha256=key, collective=collective)
        except Exception as exc:
            ctx.record("generation_failure", origin=meta["origin"], reason=str(exc)[:500])
    if pruned_swizzles:
        ctx.record("pruning", equivalence_compile_swizzles=pruned_swizzles)


def tune(op, args, ctx):
    import torch
    _python_source()
    CUDAEventProfiler = import_module(_package() + ".utils.profiler").CUDAEventProfiler
    from ..runtime import freeze, identity
    if op.get("path") != "fused_bf16" or len(args) != 4:
        raise Unsupported("requires two device scale vectors")
    ordered = nvmmh.prioritize(op, ctx, _sources(op, ctx), evt=True)
    jobs = ctx.options.get("build_jobs") or min(os.cpu_count() or 1, 4)
    exported = 0
    with ThreadPoolExecutor(jobs) as pool:
        futures = [(pool.submit(compile_binding, ctx, src, meta["generated_sha256"], meta["stream_k"]), meta)
                   for src, meta in ordered]
        for future, meta in futures:
            try:
                file = future.result()
            except Exception as exc:
                ctx.record("compile_failure", origin=meta["origin"], reason=str(exc)[:1000])
                continue
            key = meta["generated_sha256"]
            splits = (ctx.options.get("stream_k_splits", [1])
                      if meta["stream_k"] and not meta["collective"] else [1])
            for split in splits:
                try:
                    size = binding(ctx, op, file, split)(args)
                    if size > op["workspace"]:
                        raise Unsupported("EVT workspace exceeded")
                    cfg = dict(meta, split=split)
                    candidate = Candidate("cutlass_evt", "official_template", cfg, (file,), size)
                    with torch.cuda.stream(torch.cuda.default_stream()):
                        ms = float(CUDAEventProfiler(
                            ProfileCall(load(op, candidate, ctx)),
                            ctx.options.get("profiler_warmup", 3),
                            ctx.options.get("profiler_iterations", 7), args)())
                    if not 0 < ms < math.inf:
                        raise Unsupported("invalid CUDAEventProfiler time")
                    ctx.record("evt_export", id=identity(freeze(candidate, ctx.root)), profiler_ms=ms,
                               origin=meta["origin"], generated_sha256=key)
                    candidate.profiler_ms = ms
                    exported += 1
                    yield candidate
                except Exception as exc:
                    ctx.record("unbound", origin=meta["origin"], split=split, reason=str(exc)[:500])

    if not exported:
        raise Unsupported("no timed compatible CUTLASS Python visitor; inspect generation and build records")


def load(op, candidate, ctx):
    import torch
    launch = binding(ctx, op, candidate.files[0], candidate.config["split"])
    scratch = torch.empty(candidate.workspace, dtype=torch.uint8, device="cuda")
    return lambda *args: launch(args, scratch)
