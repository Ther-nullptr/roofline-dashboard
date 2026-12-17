"""Load frozen implementations. Only the table, artifacts and runtime libraries are needed."""
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path

from .. import hardware
from ..backends import Candidate, Context
from ..contracts import binding_key, role_for, blocks, digest, file_hash, physical


@lru_cache(maxsize=8)
def _shared_digest(path, inode, size, modified, changed):
    return file_hash(path)


def _artifact_hash(path):
    # Thousands of Profiler rows can share the same compiled Manifest.
    if path.name == "native_gemm.so":
        st = path.stat()
        return _shared_digest(path, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    return file_hash(path)


def freeze(candidate, root):
    data = asdict(candidate)
    data.pop("profiler_ms")
    data["files"] = list(candidate.files)
    data["sha256"] = {file: _artifact_hash(root / file) for file in candidate.files}
    return data


def identity(data):
    # Two sources can nominate the exact same executable, e.g. the first Lt recommendation.
    return digest({key: data[key] for key in ("backend", "config", "sha256", "workspace")})


def check_files(root, data):
    for name in data["files"]:
        if _artifact_hash(root / name) != data["sha256"][name]:
            raise ValueError(f"artifact hash differs: {name}")


def runtime_id():
    # Bump when changing the frozen descriptor, launch ABI or recipe semantics.
    return "l1_autotune/runtime-v1"


def _accepts(expected, actual):
    return (len(expected) == len(actual) and all(
        got["alignment"] >= need["alignment"] and dict(got, alignment=need["alignment"]) == need
        for need, got in zip(expected, actual)))


def check_inputs(op, args, *, bound_device=None):
    if len(args) != len(op["inputs"]):
        raise ValueError("wrong operand count")
    import torch
    current = torch.cuda.current_device()
    if bound_device is not None and current != bound_device:
        raise ValueError("current CUDA device differs from the loaded implementation")
    for t, spec in zip(args, op["inputs"]):
        if (not t.is_cuda or t.device.index != current or t.data_ptr() % spec["alignment"]
                or t.shape != tuple(spec["shape"]) or t.stride() != tuple(spec["stride"])
                or str(t.dtype).split(".")[-1] != spec["dtype"]):
            raise ValueError("device, shape, dtype, stride or alignment differs from the binding")


class Bound:
    def __init__(self, op, data, ctx):
        import torch
        from ..models import original
        check_files(ctx.root, data)
        candidate = Candidate(**{k: v for k, v in data.items() if k != "sha256"})
        if candidate.config.get("fast_accum") and not (
                op["precision"] == "FP8" and op.get("allow_fp8_fast_accum")):
            raise ValueError("frozen implementation requires FastAccum permission")
        model = candidate.backend == "model"
        native = op if model else physical(op, candidate.backend)
        if candidate.workspace > native["workspace"]:
            raise ValueError("insufficient workspace")
        backend = original if model else hardware.module(candidate.backend)
        self.tile = candidate.config.get("tile")
        if self.tile and candidate.config.get("transpose"):
            self.tile = [self.tile[1], self.tile[0], *self.tile[2:]]
        self.device_index = torch.cuda.current_device()
        self.launch = backend.load(native, candidate, ctx)
        self.op, self.native = op, native
        self.staged = not model and bool(native["staging"])

    def __call__(self, *args):
        check_inputs(self.op, args, bound_device=self.device_index)
        return self.run(args)

    def run(self, args, observe=None):
        if not self.staged:
            return self.launch(*args)
        import torch
        op = self.native
        output = torch.empty((self.op["m"], op["n"]), device="cuda", dtype=torch.bfloat16)
        sa, sw = args[2:4]
        for slab, part in enumerate(blocks(op, args)):
            start = slab * op["m"]
            end = start + op["m"]
            raw = self.launch(*part)
            if observe is not None:
                observe(start, end, raw)
            row = sa if sa.numel() == 1 else sa[start:end]
            scaled = raw.float().mul_(row[:, None]).mul_(sw[None, :])
            output[start:end].copy_(scaled)
            del raw, scaled
        return output


def lookup(path, key):
    table = json.loads(Path(path).read_text())
    entry = table["entries"][key]
    if binding_key(entry["contract"], entry.get("role")) != key or identity(entry["implementation"]) != entry["id"]:
        raise ValueError("lookup key or implementation differs")
    return entry


class Table:
    """Use bind(op, site) once in a hot loop, or pass dispatch to models.llama.Session."""
    def __init__(self, path, *, equivalent_device=False):
        self.root = Path(path).resolve().parent
        table = json.loads(Path(path).read_text())
        device = hardware.device()
        expected = table["device"]
        if equivalent_device:
            expected = dict(expected, uuid=device["uuid"])
        if expected != device or table["runtime"] != runtime_id():
            raise ValueError("device, driver or runtime differs from the frozen table")
        self.entries = table["entries"]
        self.ctx = Context(self.root, device, {}, None)
        self.bound = {}

    def bind(self, op, site=None):
        role = role_for(op, site)
        key = binding_key(op, role)
        if key not in self.entries and role:
            key = digest(op)
        if key not in self.entries and "inputs" in op:
            # A stronger alignment is safe. Never relax a stride, role or recipe.
            for other, entry in self.entries.items():
                saved = entry["contract"]
                if (entry.get("role") == role and dict(op, inputs=saved["inputs"]) == saved
                        and _accepts(saved["inputs"], op["inputs"])):
                    key, op = other, saved
                    break
        if key not in self.bound:
            entry = self.entries[key]
            data = entry["implementation"]
            if (op != entry["contract"] or binding_key(op, entry.get("role")) != key
                    or identity(data) != entry["id"]):
                raise ValueError("binding differs")
            self.bound[key] = Bound(op, data, self.ctx)
        return self.bound[key]

    def dispatch(self, op, args, site=None, step=None):
        return self.bind(op, site)(*args)
