"""Optional model replay for the dashboard. Search and selection are already closed."""
import json
import sys

from .. import pipeline, records
from ..contracts import digest, encode
from ..evaluation.linear_core import measure
from ..evaluation.points import dashboard
from ..models import llama
from ..runtime import Table


def bindings(captured, tables):
    """Profiles with identical model bindings can share the same observations."""
    keys = sorted(k for k, g in captured["groups"].items() if not g["contract"].get("calibration"))
    return {name: digest([(k, table["entries"][k]["id"]) for k in keys])
            for name, table in tables.items()}


def _measure(paths, reg, precision, captured, profiles):
    import torch

    cfg = reg["config"]
    if llama.assets(cfg) != reg["assets"]:
        raise ValueError("model or dataset changed since capture")
    window = llama.tokens(cfg)
    if digest(window[0].tolist()) != captured["request"]["tokens"]:
        raise ValueError("model inputs changed since capture")
    replay_cfg = dict(cfg, measurement=dict(cfg["measurement"], replay=7))
    raw = {}
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        session = dict(model=llama.Session(cfg, precision, None), window=window)
        for profile, signature in profiles.items():
            if signature in raw:
                continue
            print("replaying", precision, profile, file=sys.stderr)
            table = Table(paths[profile])
            raw[signature] = measure(session, table, dict(reg, config=replay_cfg), captured, full=False)
            torch.cuda.synchronize()
            del table
    return dict(precision=precision, profiles=profiles, raw=raw, replay=7, warmup=cfg["measurement"]["warmup"])


def report(root, replay=None):
    """Read recorded intervals by default. Only --replay may collect a missing file."""
    pipeline.verify(root)
    reg = records.verified_registration(root)
    state = records.index(root)
    stem = "diagnostic" if reg.get("mode") == "diagnostic" else "lookup"
    paths = {"strict": root / f"{stem}.strict.json", "loose": root / f"{stem}.json"}
    tables = {name: json.loads(path.read_text()) for name, path in paths.items()}
    intervals = {name: {} for name in tables}
    for p in ([replay] if replay else reg["config"]["precisions"]):
        captured = state["capture"][p]
        profiles = bindings(captured, tables)
        path = root / "intervals" / f"{p}.json"
        if path.is_file():
            data = json.loads(path.read_text())
        elif replay:
            data = _measure(paths, reg, p, captured, profiles)
            path.parent.mkdir(exist_ok=True)
            with path.open("x") as stream:
                stream.write(encode(data) + "\n")
        else:
            raise ValueError(f"missing model intervals for {p}, collect with --replay {p}")
        if data["precision"] != p or data["profiles"] != profiles:
            raise ValueError("model intervals do not match the frozen selections")
        for name, signature in profiles.items():
            intervals[name][p] = data["raw"][signature]
    return {name: dashboard(state, table, intervals=intervals[name]) for name, table in tables.items()}
