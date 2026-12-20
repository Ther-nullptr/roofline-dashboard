"""Build the upstream Universal Profiler and its matching Manifest."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from pathlib import Path
import os
import re
import signal
import subprocess
import sys

from ..contracts import encode, file_hash
from . import Context
from ..hardware import device
from .host import cutlass, cuda_target, nvcc_path


def variants(entry, enabled):
    """Retain every upstream choice except the explicitly varied functor."""
    yield entry, False
    if not enabled:
        return
    from cutlass_library.library import GemmKind, SwizzlingFunctor as F, SwizzlingFunctorTag as tags
    if entry.gemm_kind != GemmKind.Universal or "GemmIdentityThreadblockSwizzle<" not in tags[entry.swizzling_functor]:
        return
    for functor in F:
        if functor == entry.swizzling_functor:
            continue
        # The Universal interface needs get_tile_offset(int), unlike conv/Dgrad or Horizontal.
        stream = functor == getattr(F, "StreamK", None)
        if not stream and "GemmIdentityThreadblockSwizzle<" not in tags.get(functor, ""):
            continue
        item = copy(entry)
        item.swizzling_functor = functor
        item.prefix += "_stream_k" if stream else "_" + functor.name.lower()
        # Newer CUTLASS generators cache the name before we copy the registered op.
        vars(item).pop("_procedural_name", None)
        yield item, True


def universal_entries(cc, version, precisions):
    """Apply the installed generator's architecture/toolkit filters before matching contracts."""
    from cutlass_library import generator, manifest
    from cutlass_library.library import DataType as T, GemmKind, LayoutType as L
    types = {"BF16": ("bf16", "bf16", "f32"), "INT8": ("s8", "s32", "s32"),
             "INT4": ("s4", "s32", "s32"), "FP8": ("e4m3", "f32", "f32")}
    wanted = {tuple(getattr(T, name, None) for name in types[p]) for p in precisions}
    if "BF16" in precisions:
        wanted.add((T.bf16, T.f32, T.f32))  # Official parallel-reduction companion.
    args = generator.define_parser().parse_args(
        [f"--architectures={cc}", "--operations=gemm", "--kernels=all", f"--cuda-version={version}"])
    registry = manifest.Manifest(args)
    for name, generate in list(vars(generator).items()):
        if re.fullmatch(r"GenerateSM[0-9]+", name):
            generate(registry, version)
    for op in registry.operations_by_name.values():
        if getattr(op, "gemm_kind", None) != GemmKind.Universal:
            continue
        signature = (op.A.element, op.C.element, op.tile_description.math_instruction.element_accumulator)
        if (signature in wanted and op.A.element == op.B.element and
                op.A.layout == L.RowMajor and op.B.layout == L.ColumnMajor):
            yield op


def generate(out, cc, version, precisions, installed=(), schedules=False):
    from cutlass_library import generator, manifest
    from cutlass_library.library import DataType as T, GeneratorTarget
    args = generator.define_parser().parse_args([
        f"--architectures={cc}", "--operations=gemm", "--kernels=all",
        f"--cuda-version={version}", f"--build-dir={out}", f"--curr-build-dir={out}"])
    registry = manifest.Manifest(args)
    operations = {}
    has_target = False
    for base in universal_entries(cc, version, precisions):
        companion = base.A.element == getattr(T, "bf16", None) and base.C.element == T.f32
        for op, variant in variants(base, schedules and not companion):
            name = op.procedural_name()
            if name in installed:
                continue
            if name in operations:
                raise ValueError(f"duplicate CUTLASS name {name}")
            registry.append(op)
            if name in registry.operations_by_name:
                has_target |= not companion
                operations[name] = dict(swizzle=op.swizzling_functor.name, variant=variant,
                                        origin=base.procedural_name(), runtime_axes=[])
    if not has_target:
        return {}
    registry.emit(GeneratorTarget.Library)
    return operations


def library_sources(root):
    src = root / "tools/library/src"
    return [src / name for name in ("manifest.cpp", "util.cu", "singleton.cu", "operation_table.cu",
            "handle.cu", "reduction/init_reduction_operations.cu", "reduction/reduction_device.cu")]


def build(out, precisions, jobs, *, installed=(), embedded=False, schedules=False):
    root = cutlass()
    facts = device()
    nvcc = nvcc_path()
    version = re.search(r"release (\d+\.\d+)", subprocess.check_output(
        [nvcc, "--version"], text=True))[1]
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(root / "python"))
    ops = generate(out, facts["cc"], version, precisions, installed, schedules)
    if not ops:
        return 0
    lib, cli = root / "tools/library", root / "tools/profiler"
    src = lib / "src"
    arch = cuda_target(facts["cc"], nvcc)
    flags = [nvcc, "-std=c++17", "-arch=" + arch, "--expt-relaxed-constexpr",
             "-Xcompiler=-fPIC", "-O2", *["-I" + str(p) for p in (
                 root / "include", lib / "include", src, cli / "include", root / "tools/util/include")]]
    # The model reference is supplied independently. Link the CUTLASS provider only.
    stub = out / "no_reference.cpp"
    stub.write_text("#include <cutlass/library/manifest.h>\nnamespace cutlass::library {"
                    "void initialize_reference_operations(Manifest&) {}}\n")
    sources = sorted(p for p in (out / "generated").rglob("*") if p.suffix in (".cu", ".cpp"))
    if not sources:
        raise RuntimeError("installed generator did not emit library sources")
    sources += [stub, *library_sources(root)]
    if embedded:
        # Keep this Manifest and its host entry in one local DSO. A system
        # libcutlass may already be loaded for other templates in this process.
        from .cutlass_catalog import bridge_flags
        sources.append(Path(__file__).with_name("manifest.cpp"))
        flags.extend(["-Xcompiler=-fno-gnu-unique", *bridge_flags()])
    tools = sorted(p for p in (cli / "src").iterdir() if p.suffix in (".cu", ".cpp"))

    def compile_source(pair):
        index, path = pair
        obj = out / f"{index}.o"
        lang = ["-x", "cu"] if path.stem in ("performance_report", "problem_space") else []
        subprocess.run([*flags, "-c", *lang, path, "-o", obj], check=True)
        return obj

    with ThreadPoolExecutor(jobs) as pool:
        objects = list(pool.map(compile_source, enumerate(sources + tools)))
    library = out / ("native_gemm.so" if embedded else "libcutlass.so")
    link = ["-Xlinker", "-Bsymbolic"] if embedded else []
    subprocess.run([*flags, "-shared", *link, *objects[:len(sources)], "-lcuda", "-o", library], check=True)
    subprocess.run([*flags, *objects[len(sources):], "-L" + str(out), "-l:" + library.name, "-lcuda",
                    "-lcublas", "-o", out / "cutlass_profiler"], check=True)
    (out / "l1_autotune_catalog.json").write_text(encode(dict(
        target=facts["target"], compiled_target=arch, cuda=version, library_sha256=file_hash(library), operations=ops)))
    return len(ops)


def prepare(root, cfg, environment):
    """Supplement a partial installation once per run, independent of the vendor DSO."""
    from .. import policy
    from .cutlass_catalog import probe_pair
    raw = cfg["tools"]["cutlass"]
    active, precisions = [], []
    for p in cfg["precisions"]:
        if p not in ("BF16", "INT8", "INT4", "FP8"):
            continue
        for ph in raw.get("phases", policy.PHASES):
            opts = policy.tool_options(raw, ph, p)
            if (opts.get("build_supplement") and p in opts.get("precisions", [p])
                    and "matrix" in opts.get("families", ["matrix"])):
                active.append(opts)
                if p not in precisions:
                    precisions.append(p)
    if not precisions or (cfg["families"] and "matrix" not in cfg["families"]):
        return {}
    out = root / "artifacts/cutlass"
    # A prebuilt pair is a tool installation. No workload records or timings are imported.
    installed = os.getenv("L1_CUTLASS_SUPPLEMENT")
    if installed:
        import shutil
        out.mkdir()
        for name in ("cutlass_profiler", "native_gemm.so", "l1_autotune_catalog.json"):
            shutil.copy2(Path(installed) / name, out / name)
        return probe_pair(environment["device"], out / "cutlass_profiler", out / "native_gemm.so")
    jobs = max((opts.get("build_jobs") or 0 for opts in active), default=0) or min(os.cpu_count() or 1, 4)
    cmd = [sys.executable, "-B", "-m", __name__, str(out), "--supplement", "--precisions",
           *precisions, "--jobs", str(jobs)]
    if any(opts.get("schedule_extensions") for opts in active):
        cmd.append("--schedules")
    try:
        with (root / "cutlass-build.log").open("w") as log:
            with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True) as proc:
                try:
                    if proc.wait(timeout=cfg["budget"]["tool_timeout_s"]):
                        return dict(available=False, reason="supplement failed, see cutlass-build.log")
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
                    return dict(available=False, reason="supplement timed out, see cutlass-build.log")
        if not (out / "l1_autotune_catalog.json").exists():
            return dict(available=False, reason="no additional matching Universal operations")
        return probe_pair(environment["device"], out / "cutlass_profiler", out / "native_gemm.so")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return dict(available=False, reason=f"see cutlass-build.log: {exc}")


def installed_names(out, precisions):
    from .cutlass_catalog import _paths, bridge, inventory, library, probe
    facts = device()
    tool = probe(facts, {})
    if not tool["available"]:
        return set()
    _, vendor = _paths()
    library(vendor)
    ctx = Context(out.parents[1], facts, {}, lambda *a, **kw: None)
    names, _, ready = inventory(ctx, bridge(ctx, vendor))
    # Only a matching catalog can establish provenance for generated schedules.
    from .cutlass import extension_name
    names = {name for name in names if not extension_name(name) or name in tool.get("schedules", {})}
    # A companion must live in the same Manifest as the corresponding BF16 kernel.
    if "BF16" in precisions:
        names = {name for name in names if "bf16" not in name or name in ready}
    return names


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--precisions", nargs="+", choices=("BF16", "FP8", "INT8", "INT4"), required=True)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--schedules", action="store_true")
    parser.add_argument("--supplement", action="store_true")
    args = parser.parse_args()
    out = args.out.resolve()
    installed = ()
    if args.supplement:
        try:
            installed = installed_names(out, args.precisions)
        except Exception as exc:
            print("Cannot inspect installed Manifest, generating a standalone set:", exc, file=sys.stderr)
    print(build(out, args.precisions, args.jobs, installed=installed, embedded=args.supplement, schedules=args.schedules),
          "registered operations")
