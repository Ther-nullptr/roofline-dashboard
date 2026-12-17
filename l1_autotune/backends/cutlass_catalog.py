"""Installed Profiler, linked dependencies and compiled Manifest capabilities."""
import ctypes as C
import json
from functools import lru_cache
import os
from pathlib import Path
import re
import shutil
import subprocess

from . import Unsupported, nvmmh
from .host import build, cutlass, function, nvcc_path
from ..contracts import digest, file_hash


def _paths():
    exe = Path(os.getenv("L1_PROFILER") or shutil.which("cutlass_profiler") or "cutlass_profiler").resolve()
    lib = Path(os.getenv("L1_CUTLASS_LIBRARY", exe.parent.parent / "library/libcutlass.so"))
    return exe, lib.resolve()


def profiler_env(lib):
    return dict(os.environ, LD_LIBRARY_PATH=str(lib.parent) + os.pathsep + os.getenv("LD_LIBRARY_PATH", ""))


def probe(device, options):
    info = probe_pair(device, *_paths())
    from .. import policy
    from .cutlass_build import library_sources
    root = Path(os.environ.get("L1_CUTLASS", ""))
    active = [policy.tool_options(options, ph) for ph in options.get("phases", policy.PHASES)]
    can_build = bool(any(opts.get("build_supplement", True) and opts.get("schedule_extensions") for opts in active)
                     and os.getenv("L1_CUTLASS") and nvcc_path())
    if can_build and not ((root / "tools/profiler/src").is_dir()
                          and all(path.is_file() for path in library_sources(root))):
        info["supplement_gap"] = "source tree lacks the Universal Profiler build inputs"
        can_build = False
    info.update(nvmmh_version=nvmmh.version(), installed=info["available"], can_build=can_build)
    if not info["installed"] and can_build:
        info.update(available=True, installed_gap=info.pop("reason"), reason=None,
                    matrix_precisions=["BF16", "INT8", "INT4", "FP8"])
    return info


def probe_pair(device, exe, lib):
    ok = exe.is_file() and lib.is_file() and bool(os.getenv("L1_CUTLASS"))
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
    catalog = lib.with_name("l1_autotune_catalog.json")
    if catalog.is_file():
        meta = json.loads(catalog.read_text())
        if meta["library_sha256"] != info["library_sha256"]:
            return dict(info, available=False, reason="schedule catalog differs from library")
        if device and meta["target"] != device["target"]:
            return dict(info, available=False, reason="schedule build target differs from CUDA device")
        info["schedules"] = meta["operations"]
    listing = lib.parent / "generated_kernels.txt"
    if listing.is_file():
        info["generated"] = dict(count=len(listing.read_text().splitlines()), sha256=file_hash(listing))
    env = profiler_env(lib)
    if shutil.which("ldd"):
        linked = subprocess.run(["ldd", str(exe)], env=env, capture_output=True, text=True, timeout=20)
        paths = {Path(p).resolve() for p in re.findall(r"(?:libcutlass\S*|native_gemm\.so) => (/\S+)", linked.stdout)}
        # A Profiler can also record an absolute DT_NEEDED path without a SONAME.
        direct = {Path(p).resolve() for p in re.findall(r"^\s*(/\S+)\s+\(", linked.stdout, re.M)}
        if lib not in paths | direct or "not found" in linked.stdout:
            return dict(info, available=False, reason="Profiler cannot resolve the requested CUTLASS library")
        info["dependencies"] = {p.name: file_hash(p) for p in sorted(paths - {lib})}
    if device:
        for kind in ("gemm", "block_scaled_gemm"):
            help_text = subprocess.run([str(exe), f"--operation={kind}", "--help"], env=env,
                                       text=True, capture_output=True, timeout=30)
            if help_text.returncode and kind == "gemm":
                return dict(info, available=False, reason=f"Profiler --help exit {help_text.returncode}")
            flags = re.findall(r"--([a-zA-Z][a-zA-Z_0-9]*)(?=[,=\s]|$)", help_text.stdout)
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


def bridge_flags():
    root = cutlass()
    header = root / "tools/library/include"
    lib_dir = header / "cutlass/library"
    parts = [(lib_dir / "library.h").read_text()]
    for name in ("descriptions.h", "types.h"):
        extra = lib_dir / name
        if extra.is_file():
            parts.append(extra.read_text())
    combined = "\n".join(parts)
    flags = ["-I" + str(p) for p in (header, root / "include", root / "tools/util/include")]
    for symbol, marker in (("HAS_BLOCK", "struct BlockScaledGemmArguments"),
                           ("HAS_INIT_ARGS", "initialize_with_arguments"),
                           ("HAS_CLUSTER", "cluster_shape_fallback"),
                           ("HAS_FE4M3", "kFE4M3")):
        if marker in combined:
            flags.append("-D" + symbol)
    if "struct TileDescription" in combined and "cluster_shape" in combined.split("struct TileDescription", 1)[1].split("\n};", 1)[0]:
        flags.append("-DHAS_TD_CLUSTER")
    if "struct GemmUniversalArguments" in combined and "split_k_slices" in combined.split("struct GemmUniversalArguments", 1)[1].split("\n};", 1)[0]:
        flags.append("-DHAS_STREAM_K")
    return flags


def bridge(ctx, vendor):
    return build(ctx, "manifest.cpp", [*bridge_flags(), str(vendor.resolve())])


def _triple(text, allow_zero=False):
    values = [int(x) for x in text.split(",") if x]
    low = 0 if allow_zero else 1
    return values if len(values) == 3 and all(v >= low for v in values) else None


def inventory(ctx, so, precision="BF16", *, descriptors=False):
    adapter = C.CDLL(str(ctx.root / so))
    raw = function(adapter, "manifest_inventory", result=C.c_char_p)()
    if raw is None:
        raise Unsupported("CUTLASS Manifest initialization failed")
    records = [r.split("\t") for r in raw.decode().splitlines()]
    tiles = sorted({(int(r[1]), int(r[2])) for r in records})
    names = {row[0] for row in records}
    parallel = {row[0] for row in records if row[3] == precision}
    if len(names) != len(records):
        raise Unsupported("ambiguous GEMM names in CUTLASS Manifest")
    details = {}
    for row in records:
        name, tm, tn = row[0], int(row[1]), int(row[2])
        entry = dict(tile=[tm, tn, int(row[5]) if len(row) > 5 else 0],
                     stages=int(row[6]) if len(row) > 6 else 0)
        if len(row) > 4 and ":" in row[4]:
            p, order = row[4].split(":", 1)
            entry.update(precision=p, order=order)
        elif len(row) > 4 and row[4] == "-":
            entry.update(precision="-", order="-")
        if len(row) > 9:
            warps, inst, cluster = _triple(row[7]), _triple(row[8]), _triple(row[9], allow_zero=True)
            entry.update(nvmmh.geometry(warps, inst))
            if cluster is not None:
                entry["raw_cluster"] = cluster
                if all(v > 0 for v in cluster):
                    entry["cluster"] = [*cluster, *cluster]
                else:
                    eff = [cluster[0] or (2 if "_2sm" in name else 1), cluster[1] or 1, cluster[2] or 1]
                    entry["cluster"] = [*eff, *eff]
        details[name] = entry
    ctx.record("catalog", registered=len(names), sha256=digest(sorted(records)), tiles=tiles,
               parallel_precision=precision, parallel_ready=len(parallel))
    return (names, tiles, parallel, details) if descriptors else (names, tiles, parallel)
