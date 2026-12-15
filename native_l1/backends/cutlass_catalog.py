"""Installed Profiler, linked dependencies and compiled Manifest capabilities."""
import ctypes as C
from functools import lru_cache
import os
from pathlib import Path
import re
import shutil
import subprocess

from . import Unsupported
from .host import build, cutlass, function
from ..contracts import digest, file_hash


def _paths():
    exe = Path(os.getenv("QAGENT_PROFILER") or shutil.which("cutlass_profiler") or "cutlass_profiler").resolve()
    lib = Path(os.getenv("QAGENT_CUTLASS_LIBRARY", exe.parent.parent / "library/libcutlass.so"))
    return exe, lib.resolve()


def profiler_env(lib):
    return dict(os.environ, LD_LIBRARY_PATH=str(lib.parent) + os.pathsep + os.getenv("LD_LIBRARY_PATH", ""))


def probe(device, options):
    exe, lib = _paths()
    ok = exe.is_file() and lib.is_file() and bool(os.getenv("QAGENT_CUTLASS"))
    version = None
    if ok:
        header = cutlass() / "include/cutlass/version.h"
        if header.exists():
            version = ".".join(re.findall(r"#define CUTLASS_(?:MAJOR|MINOR|PATCH)\s+(\d+)", header.read_text()))
    info = dict(available=ok, families=["matrix"], profiler=str(exe), library=str(lib),
                version=version, reason=None if ok else "need Profiler, matching libcutlass and source headers")
    if not ok:
        return info
    info.update(profiler_sha256=file_hash(exe), library_sha256=file_hash(lib))
    listing = lib.parent / "generated_kernels.txt"
    if listing.is_file():
        info["generated"] = dict(count=len(listing.read_text().splitlines()), sha256=file_hash(listing))
    env = profiler_env(lib)
    if shutil.which("ldd"):
        linked = subprocess.run(["ldd", str(exe)], env=env, capture_output=True, text=True, timeout=20)
        paths = {Path(p).resolve() for p in re.findall(r"libcutlass\S* => (/\S+)", linked.stdout)}
        if lib not in paths or "not found" in linked.stdout:
            return dict(info, available=False, reason="Profiler cannot resolve the requested CUTLASS library")
        info["dependencies"] = {p.name: file_hash(p) for p in sorted(paths - {lib})}
    if device:
        for kind in ("gemm", "block_scaled_gemm"):
            help_text = subprocess.run([str(exe), f"--operation={kind}", "--help"], env=env,
                                       text=True, capture_output=True, timeout=30)
            if help_text.returncode and kind == "gemm":
                return dict(info, available=False, reason=f"Profiler --help exit {help_text.returncode}")
            flags = re.findall(r"--([a-zA-Z][a-zA-Z_0-9]*)[,\s]", help_text.stdout)
            info[kind + "_flags"] = sorted(set(flags)) if not help_text.returncode else []
    return info


@lru_cache(maxsize=2)
def library(path):
    # Load the exact vendor library before the host adapter resolves its SONAME.
    lib = C.CDLL(str(path), mode=C.RTLD_GLOBAL)
    mapped = Path("/proc/self/maps")
    deps = {}
    if mapped.is_file():
        paths = {Path(line.split(maxsplit=5)[-1]) for line in mapped.read_text().splitlines()
                 if "/libcutlass" in line}
        deps = {p.name: file_hash(p) for p in sorted(paths - {path}) if p.name.startswith("libcutlass")}
    return lib, file_hash(path), deps


def bridge(ctx, vendor):
    root = cutlass()
    header = root / "tools/library/include"
    api = (header / "cutlass/library/library.h").read_text()
    flags = ["-I" + str(p) for p in (header, root / "include", root / "tools/util/include")]
    for symbol, marker in (("HAS_BLOCK", "struct BlockScaledGemmArguments"),
                           ("HAS_INIT_ARGS", "initialize_with_arguments"),
                           ("HAS_CLUSTER", "cluster_shape_fallback")):
        if marker in api:
            flags.append("-D" + symbol)
    if "split_k_slices" in api.split("struct GemmUniversalArguments", 1)[1].split("\n};", 1)[0]:
        flags.append("-DHAS_STREAM_K")
    return build(ctx, "manifest.cpp", [*flags, "-L" + str(vendor.parent), "-l:" + vendor.name])


def inventory(ctx, so):
    adapter = C.CDLL(str(ctx.root / so))
    raw = function(adapter, "manifest_inventory", result=C.c_char_p)()
    if raw is None:
        raise Unsupported("CUTLASS Manifest initialization failed")
    records = [r.split("\t") for r in raw.decode().splitlines()]
    # Include all registered GEMMs in the lower bound. An unrelated large
    # tile can only make optional pruning more conservative.
    tiles = sorted({(int(m), int(n)) for _, m, n in records})
    names = {name for name, _, _ in records}
    ctx.record("catalog", registered=len(names), sha256=digest(sorted(records)), tiles=tiles)
    return names, tiles


def split_options(op, ctx, tiles):
    options = ctx.options
    axis = {"INT8": "integer_split_k", "INT4": "integer_split_k", "FP8": "fp8_split_k"}.get(op["precision"])
    if not axis or axis not in options or options.get("split_k_policy") != "underfilled":
        return options
    # Performance heuristic only. Never equate a large output grid with
    # hardware legality, occupancy, or evidence that a split cannot win.
    lower = None
    if tiles and all(min(tile) > 0 for tile in tiles):
        lower = min(((m + tm - 1) // tm) * ((n + tn - 1) // tn)
                    for tm, tn in tiles for m, n in ((op["m"], op["n"]), (op["n"], op["m"])))
    sms = ctx.device["sms"]
    kept = [1] if lower is not None and lower >= sms else options[axis]
    ctx.record("pruning", rule="underfilled", sms=sms, min_ctas=lower, axis=axis,
               requested=options[axis], kept=kept)
    return {**options, axis: kept}
