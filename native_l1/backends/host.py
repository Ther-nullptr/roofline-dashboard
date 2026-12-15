"""Build a host adapter once per run. Frozen calls only dlopen the recorded file."""
import ctypes as C
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

P, I, U = C.c_void_p, C.c_int, C.c_size_t


def toolkit():
    nvcc = shutil.which("nvcc")
    return Path(os.getenv("CUDA_HOME") or (Path(nvcc).resolve().parents[1] if nvcc else "/usr/local/cuda"))


def cutlass():
    path = os.getenv("QAGENT_CUTLASS")
    if not path or not (Path(path) / "include/cutlass/cutlass.h").is_file():
        from . import Unsupported
        raise Unsupported("set QAGENT_CUTLASS to the CUTLASS source tree")
    return Path(path).resolve()


def build(ctx, filename, flags=(), *, cuda=False):
    src = Path(__file__).with_name(filename)
    prefix = toolkit()
    tool = (os.environ.get("NVCC") or shutil.which("nvcc") or str(prefix / "bin/nvcc")) if cuda else os.getenv("CXX", "c++")
    switches = (["-Xcompiler=-fPIC", "-arch=" + ctx.device["target"]] if cuda else ["-fPIC"])
    if (prefix / "include/cccl").is_dir():
        switches.append("-I" + str(prefix / "include/cccl"))
    cmd = [tool, "-std=c++17", "-shared", "-O2", *switches, "-I" + str(prefix / "include"),
           str(src), "-L" + str(prefix / "lib64"), *flags]
    tag = hashlib.sha256(src.read_bytes() + str(cmd).encode()).hexdigest()[:16]
    relative = f"artifacts/{src.stem}-{tag}.so"
    path = ctx.root / relative
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        pending = path.with_suffix(".part")
        proc = subprocess.run([*cmd, "-o", str(pending)], capture_output=True, text=True,
                              timeout=ctx.options.get("timeout_s", 1200))
        if proc.returncode:
            raise RuntimeError(f"{src.name}: {proc.stderr[-1450:]}")
        pending.replace(path)
    return relative


def function(lib, name, *types, result=I):
    fn = getattr(lib, name)
    fn.argtypes = types
    fn.restype = result
    return fn


def stream():
    import torch
    return torch.cuda.current_stream().cuda_stream


def raw_output(op):
    import torch
    dtype = {"BF16": torch.bfloat16, "INT8": torch.int32, "INT4": torch.int32}
    return torch.empty((op["m"], op["n"]), device="cuda", dtype=dtype.get(op["precision"], torch.float32))
