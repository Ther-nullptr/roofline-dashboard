"""Load frozen implementations. Only the table, artifacts and runtime libraries are needed."""
from dataclasses import asdict
import json
from pathlib import Path

from .. import hardware
from ..backends import Candidate, Context
from ..contracts import blocks, digest, file_hash, layout, physical


def freeze(candidate, root):
    data = asdict(candidate)
    data["files"] = list(candidate.files)
    data["sha256"] = {file: file_hash(root / file) for file in candidate.files}
    return data


def identity(data):
    # Two sources can nominate the exact same executable, e.g. the first Lt recommendation.
    return digest({key: data[key] for key in ("backend", "config", "sha256", "workspace")})


def check_files(root, data):
    for name in data["files"]:
        if file_hash(root / name) != data["sha256"][name]:
            raise ValueError(f"artifact hash differs: {name}")


def runtime_id():
    directory = Path(__file__).resolve().parents[1]
    return digest({str(p.relative_to(directory)): file_hash(p)
                   for group in ("runtime/*.py", "backends/*.py", "models/*.py", "hardware.py", "contracts.py")
                   for p in sorted(directory.glob(group))})


def check_inputs(op, args):
    if any(not t.is_cuda or t.device.index != 0 for t in args) or [layout(t) for t in args] != op["inputs"]:
        raise ValueError("device, shape, dtype, stride or alignment differs from the binding")


class Bound:
    def __init__(self, op, data, ctx):
        from ..models import original
        check_files(ctx.root, data)
        candidate = Candidate(**{k: v for k, v in data.items() if k != "sha256"})
        model = candidate.backend == "model"
        native = op if model else physical(op)
        if candidate.workspace > native["workspace"]:
            raise ValueError("insufficient workspace")
        backend = original if model else hardware.module(candidate.backend)
        self.launch = backend.load(native, candidate, ctx)
        self.op, self.native = op, native
        self.staged = not model and op["family"] == "matrix" and op["precision"] != "BF16"

    def __call__(self, *args):
        check_inputs(self.op, args)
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
    if digest(entry["contract"]) != key or identity(entry["implementation"]) != entry["id"]:
        raise ValueError("lookup key or implementation differs")
    return entry


class Table:
    """Use bind(op) once in a hot loop, or pass dispatch to models.llama.Session."""
    def __init__(self, path):
        self.root = Path(path).resolve().parent
        table = json.loads(Path(path).read_text())
        device = hardware.device()
        if table["device"] != device or table["runtime"] != runtime_id():
            raise ValueError("device, driver or runtime differs from the frozen table")
        self.entries = table["entries"]
        self.ctx = Context(self.root, device, {}, None)
        self.bound = {}

    def bind(self, op):
        key = digest(op)
        if key not in self.bound:
            entry = self.entries[key]
            data = entry["implementation"]
            if op != entry["contract"] or identity(data) != entry["id"]:
                raise ValueError("binding differs")
            self.bound[key] = Bound(op, data, self.ctx)
        return self.bound[key]

    def dispatch(self, op, args, site=None, step=None):
        return self.bind(op)(*args)
