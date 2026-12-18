"""Orchestrate capture, independent native searches and a fresh replay process."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

from . import hardware
from .contracts import binding_key, digest, encode
from .evaluation.contest import compete, formal, next_choice, replay
from .evaluation.qualification import qualify
from .evaluation import audit, functional
from .evaluation.timing import adjudicate
from .models import llama
from .models.capture import capture
from .records import SCHEMA, append, apply_backfill, code_id, index, verified_registration, strict_view
from .evaluation.numerics import NumericError, strict_policy
from .runtime import check_files, identity, runtime_id


def register(cfg, name, *, functional=False, inspect=False, diagnostic=False):
    if inspect and functional:
        raise ValueError("choose inspect or functional")
    if functional and cfg["limit_per_family_phase"] != 1:
        raise ValueError("use a bounded config such as l1_autotune/configs/smoke.json for --functional")
    environment = hardware.probe(cfg)
    if environment["device"] is None:
        raise RuntimeError(environment["reason"])
    registration = dict(config=cfg, code=code_id(core=True), runtime=runtime_id(), environment=environment,
                        schema=SCHEMA,
                        assets=llama.assets(cfg))
    if inspect:
        registration["mode"] = "inspect"
    elif functional:
        registration["mode"] = "functional"
    elif diagnostic:
        registration["mode"] = "diagnostic"
    if not name:
        name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_l1_autotune")
    if name in (".", "..") or Path(name).name != name:
        raise ValueError("run name must be a single directory name")
    root = Path("runs", name).resolve()
    root.mkdir(parents=True)
    (root / "artifacts").mkdir()
    if not inspect and environment["tools"].get("cutlass", {}).get("can_build"):
        from .backends.cutlass_build import prepare
        registration["cutlass_build"] = prepare(root, cfg, environment)
    (root / "registration.json").write_text(encode(registration) + "\n")
    append(root, "registered", registration=digest(registration))
    return root


def _entries(state, captured):
    """Individual replay is sufficient for partial tables and calibration."""
    entries = {}
    for key, group in captured["groups"].items():
        result = state["replay"].get(key)
        if not result or not result["executable"]:
            continue
        formal = state["formal"][key]
        uid = formal["selection"]["selected"]
        data = formal["finalists"][uid]
        if uid != result["id"] or identity(data) != uid:
            raise ValueError("replay changed the selected implementation")
        entries[key] = dict(contract=group["contract"], id=uid, artifact_id=digest(data["sha256"]),
                            implementation=data, status=formal["selection"]["status"],
                            performance=result["performance"])
    return entries


def _complete_model(original, entries):
    request = original["request"]
    model = {k for k, g in original["groups"].items() if not g["contract"].get("calibration")}
    return len(model) == request["observed_contracts"] - request.get("calibration_contracts", 0) and model <= entries.keys()


def _chain(root, registration, state, p, session, prefix=""):
    from .evaluation.linear_core import measure
    from .runtime import Table
    original = state["capture"][p]
    entries = _entries(state, original)
    if not _complete_model(original, entries):
        return
    pending = dict(device=registration["environment"]["device"], runtime=registration["runtime"], entries=entries)
    table = Table(root / "lookup.json", pending=pending)
    execution = _static_forward(registration["config"], p, original, table, session=session)
    state["execution"][p] = append(root, prefix + "execution", key=p, **execution)
    raw = measure(session, table, registration, original, full=False)
    state["aggregate"][p] = append(root, prefix + "aggregate", key=p, **raw)
    if "parent" in registration:
        return  # Re-selection requests the raw dashboard intervals only.
    if p == "BF16":
        # No online preparation or writeback. Both graph boundaries coincide.
        full = dict(tokens=raw["tokens"], steps=[{k: row[k] for k in ("step", "calls", "samples_ms")}
                                                for row in raw["steps"]], same_as="aggregate")
    else:
        full = measure(session, table, registration, original, full=True)
    if raw["tokens"] != full["tokens"]:
        raise ValueError("GEMM and unfused projections produced different tokens")
    state["linear"][p] = append(root, prefix + "linear", key=p, **full)


def _forward_profile(root, registration, state, p, session, groups, *, strict):
    cfg = registration["config"]
    profile = "strict" if strict else "loose"
    limits = strict_policy(cfg["measurement"], p) if strict else cfg["measurement"]
    active = dict(registration, config=dict(cfg, measurement=limits))
    while True:
        view = strict_view(state, limits, precisions=[p]) if strict else state
        if p in view["aggregate" if "parent" in registration else "linear"]:
            return
        try:
            return _chain(root, active, view, p, session, "strict_" if strict else "")
        except NumericError as exc:
            key, site, step = exc.location
            event = state["formal"][key]
            failed = view["formal"][key]["selection"]["selected"]
            choice = next_choice(event, groups[key].calls, limits, profile)
            row = append(root, "backfill", key=key, profile=profile, precision=p, failed=failed,
                         site=site, step=step, numeric=exc.evidence, choice=choice)
            apply_backfill(state, row)
        if not choice["selected"]:
            return
        # A candidate already replayed for the other profile keeps its receipt.
        if not any(state[name].get(key, {}).get("id") == choice["selected"]
                   for name in ("replay", "strict_replay")):
            receipt = replay(root, registration, key, groups[key], event, strict=strict)
            state[receipt["event"]][key] = receipt


def _worker(root, p, stage):
    import torch
    registration = verified_registration(root)
    state = index(root)
    registration["qualification_s"] = state["qualification_s"]
    if hardware.device() != registration["environment"]["device"] or code_id(core=True) != registration["code"]:
        raise ValueError("registered CUDA device or code changed")
    torch.backends.cuda.matmul.allow_tf32 = False
    session = {}
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        groups = capture(root, registration, p, state["capture"].get(p), session=session)
        if stage == "inspect":
            return
        torch.cuda.empty_cache()
        for key, group in groups.items():
            if stage == "search" and key in state["shortlist"]:
                continue
            if stage == "replay":
                event = state["formal"].get(key)
                if not event:
                    continue
                winner = event["selection"]["selected"]
                other = event.get("strict_selection", {}).get("selected")
                for strict, uid in ((False, winner), (True, other)):
                    receipt = "strict_replay" if strict else "replay"
                    if not uid or (strict and uid == winner) or key in state[receipt]:
                        continue
                    try:
                        state[receipt][key] = replay(root, registration, key, group, event, strict=strict)
                    except Exception as exc:
                        append(root, "group_error", key=key, stage=receipt, precision=p, reason=str(exc)[:1600])
                continue
            op = group.op
            print(stage, p, op["phase"], op["family"], (op["m"], op["n"], op["k"]), flush=True)
            try:
                if stage in ("discover", "validate"):
                    functional.exercise(root, registration, state, key, group, stage)
                else:
                    compete(root, registration, state["discovery"], key, group)
            except Exception as exc:
                append(root, "group_error", key=key, stage=stage, precision=p, reason=str(exc)[:1600])
        if stage == "search":
            del groups
            state = index(root)
            for key, group, qualified in qualify(root, registration, state, p, session):
                try:
                    formal(root, registration, key, group, qualified)
                except Exception as exc:
                    append(root, "group_error", key=key, stage="formal", precision=p, reason=str(exc)[:1600])
        elif stage == "replay":
            # Retain just the canonical input in case a replacement lacks a replay.
            for key, group in groups.items():
                if key in state["formal"]:
                    tag = state["formal"][key]["input"]
                    group.samples = {tag: group.samples[tag]}
                group.control = None
            for strict in (False, True):
                try:
                    _forward_profile(root, registration, state, p, session, groups, strict=strict)
                except ValueError as exc:
                    stage_name = "strict_forward" if strict else "loose_forward"
                    append(root, "stage_error", precision=p, stage=stage_name, reason=str(exc)[:1600])


def _raw_table(root, registration, state, coverage):
    entries, decisions = {}, Counter()
    for p, original in state["capture"].items():
        accepted = _entries(state, original)
        complete = _complete_model(original, accepted)
        for k, group in original["groups"].items():
            if k not in accepted:
                status = state["formal"].get(k, {}).get("selection", {})
                decisions["no_winner" if status.get("status") == "no_winner" else "unverified"] += 1
                continue
            if complete and not group["contract"].get("calibration") and p not in state["execution"]:
                decisions["forward_unverified"] += 1
                continue
            entry = accepted[k]
            check_files(root, entry["implementation"])
            entries[k] = entry
            decisions[entry["status"]] += 1
    coverage["published_calls"] = sum(len(g["calls"]) for c in state["capture"].values()
                                      for key, g in c["groups"].items() if key in entries)
    return dict(device=registration["environment"]["device"], runtime=registration["runtime"],
                schema=registration["schema"], entries=entries, executed=sorted(state["execution"])), dict(decisions), coverage


def build_table(root, registration, state, *, details=False, deep=True):
    coverage = audit.coverage(root, registration, state, details, deep=deep)
    if registration.get("schema", 1) >= 9:
        return _raw_table(root, registration, state, coverage)
    # Historical prepacked-to-BF16 ledgers keep their original decision rules.
    entries = {}
    decisions = Counter()
    for capture_row in state["capture"].values():
        for key, group in capture_row["groups"].items():
            op = group["contract"]
            if key != binding_key(op, group.get("role")):
                raise ValueError("contract key changed")
            if key not in state["replay"]:
                selection = state["formal"].get(key, {}).get("selection", {})
                decisions[selection["status"] if selection and not selection["selected"] else "unverified"] += 1
                continue
            formal, result = state["formal"][key], state["replay"][key]
            decision = adjudicate(formal, result["timing"], registration, op, result.get("disqualified", {}))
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
                if group.get("role"):
                    entries[key]["role"] = group["role"]
    return dict(device=registration["environment"]["device"], runtime=registration["runtime"],
                entries=entries), dict(decisions), coverage


def verify(root, *, publish=False, details=False, points=False, linear=False):
    registration = verified_registration(root)
    state = index(root)
    if registration.get("mode") == "inspect":
        return audit.inspection(root, registration, state)
    if registration.get("mode") == "functional":
        coverage = audit.coverage(root, registration, state, details, deep=not publish)
        return dict(functional.summary(root, registration, state), coverage=coverage)
    table, decisions, coverage = build_table(root, registration, state, details=details, deep=not publish)
    diagnostic = registration.get("mode") == "diagnostic"
    schema = registration.get("schema", 1)
    if schema >= 10:
        table["search"] = registration["config"]["search"]
        if schema >= 11:
            table["profile"] = "loose"
        elif "FP8" in state["capture"]:
            table["fp8"] = "loose"

    def publish_table(path, table):
        if publish:
            pending = path.with_suffix(".pending")
            pending.write_text(encode(table) + "\n")
            pending.replace(path)
        elif json.loads(path.read_text()) != table:
            raise ValueError(f"{path.name} differs from verified replay results")

    if diagnostic:
        coverage["published_calls"] = 0
    else:
        publish_table(root / "lookup.json", table)
    missing = sorted(set(registration["config"]["precisions"]) - state["capture"].keys())
    tools = {}
    for row in state["discovery"].values():
        tools.setdefault(row["backend"], Counter())[row["status"]] += 1
    finished = "aggregate" if "parent" in registration else "linear"
    incomplete = [p for p, rec in state["capture"].items() if registration.get("schema", 1) >= 9
                  and len(rec["groups"]) == rec["request"]["observed_contracts"] and p not in state[finished]]
    result = dict(execution=state["execution"], incomplete=incomplete, run=str(root),
                  captured=list(state["capture"]), missing=missing, decisions=decisions,
                  entries=len(table["entries"]), tools=tools, coverage=coverage,
                  runtime_matches=runtime_id() == table["runtime"])
    result["search"] = registration["config"].get("search", "native")
    if points:
        result["workload"] = digest({k: (g["inputs"], g["calls"]) for c in state["capture"].values()
                                     for k, g in c["groups"].items()})
    if schema >= 11 or (schema == 10 and "FP8" in state["capture"]):
        limits = strict_policy(registration["config"]["measurement"])
        precisions = list(state["capture"]) if schema >= 11 else ["FP8"]
        view = strict_view(state, limits, precisions=precisions)
        second, outcomes, _ = _raw_table(root, registration, view, {})
        second["search"] = result["search"]
        second["profile" if schema >= 11 else "fp8"] = "strict"
        if not diagnostic:
            publish_table(root / "lookup.strict.json", second)
        missing_keys = {p: sorted(state["capture"][p]["groups"].keys() - second["entries"].keys())
                        for p in precisions}
        strict = dict(entries=len(second["entries"]), decisions=outcomes,
                      execution={p: view["execution"][p] for p in precisions if p in view["execution"]},
                      missing=[key for keys in missing_keys.values() for key in keys],
                      missing_by_precision=missing_keys,
                      incomplete=[p for p in precisions if p not in view[finished] and
                                  len(state["capture"][p]["groups"]) == state["capture"][p]["request"]["observed_contracts"]])
        if points:
            from .evaluation.points import dashboard
            points_by_precision = dashboard(view, second)
            strict["dashboard"] = {p: points_by_precision[p] for p in precisions}
        if linear:
            strict["linear_core"] = {name: {p: view[name][p] for p in precisions if p in view[name]}
                                     for name in ("aggregate", "linear")}
        result["strict"] = strict
    if diagnostic:
        result["mode"] = "diagnostic"
    if points:
        from .evaluation.points import dashboard
        result["dashboard"] = dashboard(state, table)
    if linear:
        result["linear_core"] = {name: state[name] for name in ("aggregate", "linear")}
    return result


def execute_table(root, *, strict=False):
    import torch
    from .runtime import Table
    reg, state = verified_registration(root), index(root)
    table = Table(root / ("lookup.strict.json" if strict else "lookup.json"))
    if llama.assets(reg["config"]) != reg["assets"]:
        raise ValueError("model or corpus differs from the registered assets")
    cfg = reg["config"]
    with torch.inference_mode():
        return {p: _static_forward(dict(cfg, measurement=strict_policy(cfg["measurement"], p)) if strict else cfg,
                                   p, original, table)
                for p, original in state["capture"].items() if not strict or reg["schema"] >= 11 or p == "FP8"}


def _static_forward(cfg, precision, original, table, *, session=None):
    """Every model call uses the LUT and a local reference on its actual inputs."""
    from .evaluation.numerics import Reference, sample_seed
    calls = {}
    worst = {"relative_l2": 0., "peak": 0.}

    def dispatch(op, args, site, step):
        calls.setdefault(digest(op), []).append([site, step])
        ref = Reference(op, args, cfg["measurement"], seed=sample_seed("static", site, step))
        result = table.dispatch(op, args, site, step)
        try:
            score = ref.output(result)
        except ValueError as exc:
            if isinstance(exc, NumericError) and exc.evidence["kind"] == "matrix_error":
                exc.location = (digest(op), site, step)
                raise
            raise ValueError(f"{site} step {step}: {exc}") from exc
        for metric in worst:
            worst[metric] = max(worst[metric], score.get(metric, 0.))
        return result

    request = llama.collect(cfg, precision, dispatch, session=session)
    expected = {k: g["calls"] for k, g in original["groups"].items() if not g["contract"].get("calibration")}
    if any(original["request"][k] != v for k, v in request.items()) or calls != expected:
        raise ValueError("static forward changed the token window or real call sequence")
    return dict(status="passed", calls=sum(map(len, calls.values())), steps=request["steps"],
                kv_length=request["kv_length"], worst=worst)


def _same_environment(current, registered):
    # Per-query clock telemetry is diagnostic. Resume still pins binaries,
    # device, driver, native packages, policy and model inputs.
    def stable(env):
        return dict(env, tools={name: {k: v for k, v in tool.items() if k != "cost_model_telemetry"}
                                for name, tool in env["tools"].items()})
    return stable(current) == stable(registered)


def run(root, *, resume=False):
    registration = verified_registration(root)
    cfg = registration["config"]
    if registration.get("schema") != SCHEMA:
        raise ValueError("resume archived runs using their registered source snapshot")
    if resume and (code_id(core=True) != registration["code"] or not _same_environment(hardware.probe(cfg), registration["environment"])
                   or llama.assets(cfg) != registration["assets"]):
        raise ValueError("code, tools, device or model changed. Use a new run.")
    print(root, flush=True, file=sys.stderr)
    stages = {"inspect": ("inspect",), "functional": ("discover", "validate")}.get(
        registration.get("mode"), ("search", "replay"))
    inherited = None
    if "parent" in registration:
        stages = ("replay",)
        inherited = index(root)
    for p in cfg["precisions"]:
        for stage in stages:
            state = inherited or index(root)
            keys = state["capture"].get(p, {}).get("groups", {}).keys()
            if stage == "inspect" and p in state["capture"]:
                continue
            if stage == "validate" and not keys:
                continue
            if stage == "search" and keys and keys <= state["formal"].keys():
                continue
            if stage == "replay":
                done = "aggregate" if "parent" in registration else "linear"
                if not keys or (p in state[done] and p in strict_view(
                        state, strict_policy(cfg["measurement"], p), precisions=[p])[done]):
                    continue
            cmd = [sys.executable, "-B", "-m", "l1_autotune.pipeline", str(root), p, stage]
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
