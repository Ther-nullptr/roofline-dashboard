"""Orchestrate capture, independent native searches and a fresh replay process."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from . import hardware
from .contracts import digest, encode
from .evaluation.contest import compete, replay
from .evaluation import audit, functional
from .evaluation.timing import decide
from .models import llama
from .models.capture import capture
from .records import append, code_id, index, rows, verified_registration
from .runtime import check_files, identity, runtime_id


def register(cfg, name, *, functional=False, inspect=False):
    if inspect and functional:
        raise ValueError("choose inspect or functional")
    if functional and cfg["limit_per_family_phase"] != 1:
        raise ValueError("use a bounded config such as native_l1/configs/smoke.json for --functional")
    environment = hardware.probe(cfg)
    if environment["device"] is None:
        raise RuntimeError(environment["reason"])
    registration = dict(config=cfg, code=code_id(core=True), runtime=runtime_id(), environment=environment,
                        schema=3,
                        assets=llama.assets(cfg))
    if inspect:
        registration["mode"] = "inspect"
    elif functional:
        registration["mode"] = "functional"
    if not name:
        name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_native_l1")
    if name in (".", "..") or Path(name).name != name:
        raise ValueError("run name must be a single directory name")
    root = Path("runs", name).resolve()
    root.mkdir(parents=True)
    (root / "artifacts").mkdir()
    (root / "registration.json").write_text(encode(registration) + "\n")
    append(root, "registered", registration=digest(registration))
    return root


def _worker(root, p, stage):
    import torch
    registration = verified_registration(root)
    state = index(root)
    if hardware.device() != registration["environment"]["device"] or code_id(core=True) != registration["code"]:
        raise ValueError("registered CUDA device or code changed")
    existing = state["capture"].get(p)
    pending = {k: v for k, v in state["formal"].items()
               if k not in state["replay"] and v["precision"] == p}
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        start = (root / "results.jsonl").stat().st_size
        groups = capture(root, registration, p, existing, pending if stage == "replay" else None)
        if stage == "inspect":
            return
        if stage == "search" and existing is None:
            # Bind the just-recorded fingerprints without copying GPU tensors again.
            existing = next(r for r in rows(root, start) if r["event"] == "capture" and r["key"] == p)
        torch.cuda.empty_cache()
        for key, group in groups.items():
            if (key not in pending if stage == "replay" else key in state["formal"]):
                continue
            op = group.op
            print(stage, p, op["phase"], op["family"], (op["m"], op["n"], op["k"]), flush=True)
            try:
                if stage in ("discover", "validate"):
                    functional.exercise(root, registration, state, key, group, stage)
                elif stage == "replay":
                    if pending[key]["capture_sha256"] != digest(existing["groups"][key]):
                        raise ValueError("formal comparison belongs to a different capture")
                    replay(root, registration, key, group, pending[key])
                else:
                    compete(root, registration, state["discovery"], key, group, existing["groups"][key])
            except Exception as e:
                append(root, "group_error", key=key, stage=stage, precision=p,
                       reason=f"{type(e).__name__}: {e}"[:1600])


def build_table(root, registration, state, *, details=False):
    coverage = audit.coverage(root, registration, state, details)
    entries = {}
    decisions = Counter()
    for capture_row in state["capture"].values():
        for key, group in capture_row["groups"].items():
            op = group["contract"]
            if key != digest(op):
                raise ValueError("contract key changed")
            if key not in state["replay"]:
                decisions["unverified"] += 1
                continue
            formal, result = state["formal"][key], state["replay"][key]
            decision = decide(formal["timing"], result["timing"], formal["baseline"],
                              registration["config"]["measurement"], legacy=registration.get("schema", 1) < 3)
            if (decision != result["decision"] or result["verified"] != len(group["calls"]) or
                    formal["finalists"][formal["baseline"]] != group["baseline"] or
                    formal["finalists"].keys() != formal["timing"]["samples_ms"].keys()):
                raise ValueError("inconsistent replay evidence")
            decisions[decision["status"]] += 1
            winner = decision["selected"]
            if winner is not None:
                data = formal["finalists"][winner]
                if identity(data) != winner:
                    raise ValueError("finalist identity changed")
                check_files(root, data)
                entries[key] = dict(contract=op, id=winner, implementation=data, status=decision["status"])
    return dict(device=registration["environment"]["device"], runtime=registration["runtime"],
                entries=entries), dict(decisions), coverage


def verify(root, *, publish=False, details=False):
    registration = verified_registration(root)
    state = index(root)
    if registration.get("mode") == "inspect":
        return audit.inspection(root, registration, state)
    if registration.get("mode") == "functional":
        coverage = audit.coverage(root, registration, state, details)
        return dict(functional.summary(root, registration, state), coverage=coverage)
    table, decisions, coverage = build_table(root, registration, state, details=details)
    path = root / "lookup.json"
    if publish:
        pending = root / "lookup.pending"
        pending.write_text(encode(table) + "\n")
        pending.replace(path)
    elif json.loads(path.read_text()) != table:
        raise ValueError("table differs from verified replay results")
    missing = sorted(set(registration["config"]["precisions"]) - state["capture"].keys())
    tools = {}
    for row in state["discovery"].values():
        tools.setdefault(row["backend"], Counter())[row["status"]] += 1
    return dict(run=str(root), captured=list(state["capture"]), missing=missing, decisions=decisions,
                entries=len(table["entries"]), tools=tools, coverage=coverage,
                runtime_matches=runtime_id() == table["runtime"])


def execute_table(root):
    """Recollect real examples, then call only the published inference API."""
    import torch
    from .evaluation.numerics import Reference
    from .runtime import Table

    reg, state = verified_registration(root), index(root)
    table = Table(root / "lookup.json")
    if llama.assets(reg["config"]) != reg["assets"]:
        raise ValueError("model or corpus differs from the registered assets")
    examples, checked = 0, 0
    forwards = {}
    with torch.inference_mode():
        for p, original in state["capture"].items():
            keys = original["groups"].keys() & table.entries.keys()
            missing = original["request"]["observed_contracts"] - len(keys)
            if missing:
                forwards[p] = dict(status="partial_table", missing=missing)
            if not keys:
                continue
            groups = capture(root, reg, p, original, None)
            for key in keys:
                group = groups[key]
                op = group.op
                run = table.bind(op)
                for args in group.samples.values():
                    ref = Reference(op, args, reg["config"]["measurement"])
                    ref.output(run(*args))
                    examples += 1
                checked += 1
            del groups
            if not missing:
                forwards[p] = _static_forward(reg["config"], p, original, table)
    if not checked or checked != len(table.entries):
        raise ValueError("no complete static execution check")
    return dict(contracts=checked, real_inputs=examples, forwards=forwards)


def _static_forward(cfg, precision, original, table):
    """All sites must dispatch through the table, with no baseline fallback."""
    calls = {}

    def dispatch(op, args, site, step):
        calls.setdefault(digest(op), []).append([site, step])
        return table.dispatch(op, args)

    request = llama.collect(cfg, precision, dispatch)
    if (any(original["request"][k] != v for k, v in request.items()) or
            calls != {k: g["calls"] for k, g in original["groups"].items()}):
        raise ValueError("static forward changed the token window or real call sequence")
    return dict(status="passed", calls=sum(map(len, calls.values())),
                steps=request["steps"], kv_length=request["kv_length"])


def run(root, *, resume=False):
    registration = verified_registration(root)
    cfg = registration["config"]
    if resume and (code_id(core=True) != registration["code"] or hardware.probe(cfg) != registration["environment"]
                   or llama.assets(cfg) != registration["assets"]):
        raise ValueError("code, tools, device or model changed. Use a new run.")
    print(root, flush=True, file=sys.stderr)
    stages = {"inspect": ("inspect",), "functional": ("discover", "validate")}.get(
        registration.get("mode"), ("search", "replay"))
    for p in cfg["precisions"]:
        for stage in stages:
            state = index(root)
            keys = state["capture"].get(p, {}).get("groups", {}).keys()
            if stage == "inspect" and p in state["capture"]:
                continue
            if stage == "validate" and not keys:
                continue
            if stage == "search" and keys and keys <= state["formal"].keys():
                continue
            if stage == "replay" and not ((keys & state["formal"].keys()) - state["replay"].keys()):
                continue
            cmd = [sys.executable, "-B", "-m", "native_l1.pipeline", str(root), p, stage]
            result = subprocess.run(cmd, stdout=sys.stderr)
            if result.returncode:
                append(root, "worker_error", precision=p, stage=stage, exit=result.returncode)
    return verify(root, publish=True)


if __name__ == "__main__":
    path, precision, phase = sys.argv[1:]
    try:
        _worker(Path(path), precision, phase)
    except Exception as exc:
        append(Path(path), "stage_error", precision=precision, stage=phase,
               reason=f"{type(exc).__name__}: {exc}"[:1600])
        raise
