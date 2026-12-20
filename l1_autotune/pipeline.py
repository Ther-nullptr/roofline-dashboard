"""Capture baseline inputs and freeze independent operator selections."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

from . import guidance, hardware
from .contracts import binding_key, digest, encode
from .evaluation.contest import compete, formal
from .evaluation.qualification import qualify
from .evaluation import audit, functional
from .evaluation.timing import adjudicate
from .models import llama
from .models.capture import capture
from .records import append, code_id, index, verified_registration, strict_view
from .evaluation.numerics import NumericError, accuracy_scope, strict_policy
from .runtime import check_files, identity, runtime_id


def register(cfg, name, *, functional=False, inspect=False, diagnostic=False, guided=None, reuse_discovery=None):
    if not inspect and cfg["search"] != ("guided_extended" if guided else "native"):
        raise ValueError("use run for Native or discover --policy for Agent-guided Extended")
    if inspect and functional:
        raise ValueError("choose inspect or functional")
    if functional and cfg["limit_per_family_phase"] != 1:
        raise ValueError("use a bounded config such as l1_autotune/configs/smoke.json for --functional")
    environment = hardware.probe(guided["ceiling"] if guided else cfg)
    if environment["device"] is None:
        raise RuntimeError(environment["reason"])
    if "precision_scope" in environment:
        selected = environment["precision_scope"]["selected"]
        if not selected:
            raise ValueError("no precision evidence from Profiler, specify workload precisions after probe")
        cfg = dict(cfg, precisions=selected)
        if guided:
            guided = dict(guided, ceiling=dict(guided["ceiling"], precisions=selected))
    registration = dict(config=cfg, code=code_id(core=True), runtime=runtime_id(), environment=environment,
                        schema=16 if guided else 15,
                        assets=llama.assets(cfg))
    if guided:
        registration["guided"] = guided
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
    if reuse_discovery:
        from .reuse import attach
        attach(root, registration, reuse_discovery.resolve())
    elif not inspect and "cutlass" in cfg["tools"] and environment["tools"]["cutlass"].get("can_build"):
        from .backends.cutlass_build import prepare
        registration["cutlass_build"] = prepare(root, cfg, environment)
    (root / "registration.json").write_text(encode(registration) + "\n")
    append(root, "registered", schema=registration["schema"], registration=digest(registration))
    if reuse_discovery:
        append(root, "reuse_discovery", **registration["discovery_source"]["summary"])
    return root


def _entries(state, captured):
    """Read historical tables with the replay requirement of their original schema."""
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


def _worker(root, p, stage):
    import torch
    registration = verified_registration(root)
    state = index(root)
    guidance.restore(registration, state)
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
        if "guided" in registration:
            if stage in ("discover", "supplement") and "pool_frozen" not in state:
                if p not in state["capture"]:
                    state = index(root)
                return guidance.collect(root, registration, state, groups, stage == "supplement")
            if stage != "search" or "pool_frozen" not in state:
                raise ValueError("expected frozen discovery before competition")
        if stage == "replay":  # Archived reselect command only.
            from .evaluation.reselect import replay_parent
            return replay_parent(root, registration, state, p, session, groups)
        for key, group in groups.items():
            if stage == "search" and key in state["shortlist"]:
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
            registration["qualification_s"] = state["qualification_s"]
            for key, group, qualified in qualify(root, registration, state, p, session):
                try:
                    formal(root, registration, key, group, qualified)
                except Exception as exc:
                    append(root, "group_error", key=key, stage="formal", precision=p, reason=str(exc)[:1600])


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
    if registration.get("schema", 1) >= 15:
        table, report = _operator_table(root, registration, state, "loose")
        return table, report["decisions"], coverage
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


def _operator_table(root, registration, state, profile):
    from statistics import median
    entries, decisions, missing = {}, Counter(), {}
    for precision, captured in state["capture"].items():
        missing[precision] = []
        for key, group in captured["groups"].items():
            final = state["formal"].get(key, {})
            pick = final.get("strict_selection") if profile == "strict" else None
            pick = pick or final.get("selection", {"status": "unmeasured"})
            decisions[pick["status"]] += 1
            uid = pick.get("selected")
            if not uid:
                missing[precision].append(key)
                continue
            data = final["finalists"][uid]
            check_files(root, data)
            entry = dict(contract=group["contract"], id=uid, implementation=data, status=pick["status"],
                         artifact_id=digest(data["sha256"]))
            if pick["status"] != "fixed_operator":
                entry["p50_ms"] = median(final["timing"]["samples_ms"][uid])
            entries[key] = entry
    table = dict(schema=registration["schema"], device=registration["environment"]["device"],
                 runtime=registration["runtime"], profile=profile, search=registration["config"]["search"],
                 entries=entries)
    return table, dict(entries=len(entries), decisions=dict(decisions), missing_by_precision=missing,
                       incomplete=[p for p, keys in missing.items() if keys])


def verify(root, *, publish=False, details=False, points=False, linear=False):
    registration = verified_registration(root)
    state = index(root)
    guidance.restore(registration, state)
    if "guided" in registration and "pool_frozen" not in state:
        raise ValueError("discovery in progress, use review")
    if registration.get("mode") == "inspect":
        return audit.inspection(root, registration, state)
    if registration.get("mode") == "functional":
        coverage = audit.coverage(root, registration, state, details, deep=not publish)
        return dict(functional.summary(root, registration, state), coverage=coverage)
    cfg = registration["config"]
    diagnostic = registration.get("mode") == "diagnostic"
    schema = registration.get("schema", 1)
    result = dict(run=str(root), search=cfg.get("search", "native"), captured=list(state["capture"]),
                  missing=sorted(set(cfg["precisions"]) - state["capture"].keys()))
    if diagnostic:
        result["mode"] = "diagnostic"
    if points:
        result["workload"] = digest({k: (g["inputs"], g["calls"]) for c in state["capture"].values()
                                     for k, g in c["groups"].items()})

    def publish_table(path, table):
        if publish:
            pending = path.with_suffix(".pending")
            pending.write_text(encode(table) + "\n")
            pending.replace(path)
        elif json.loads(path.read_text()) != table:
            raise ValueError(f"{path.name} differs from verified results")

    if schema >= 15:
        if linear:
            raise ValueError("Linear Core is a model measurement available only in earlier runs")
        from .evaluation.points import operator_points
        coverage = audit.coverage(root, registration, state, details, deep=not publish)
        result.update(coverage=coverage, accuracy=accuracy_scope(cfg["measurement"]),
                      runtime_matches=runtime_id() == registration["runtime"])
        if "guided" in registration:
            from .evaluation.points import _search_cost
            result["guided"] = dict(initial=registration["guided"]["plan"], review=state["review_decision"]["plan"],
                                    pool=state["pool_frozen"]["pool"], **_search_cost(root))
            if "discovery_source" in registration:
                result["guided"]["reuse"] = registration["discovery_source"]["summary"]
        stem = "diagnostic" if diagnostic else "lookup"
        for profile, suffix in (("loose", ""), ("strict", ".strict")):
            frozen, report = _operator_table(root, registration, state, profile)
            publish_table(root / f"{stem}{suffix}.json", frozen)
            if points:
                report["dashboard"] = operator_points(state, frozen)
            if profile == "loose":
                result.update(report)
                coverage["published_calls"] = 0 if diagnostic else sum(
                    len(g["calls"]) for c in state["capture"].values()
                    for k, g in c["groups"].items() if k in frozen["entries"])
            else:
                report["missing"] = [k for keys in report["missing_by_precision"].values() for k in keys]
                result["strict"] = report
        return result

    # Archived experiments retain their recorded replay and model interval requirements.
    table, decisions, coverage = build_table(root, registration, state, details=details, deep=not publish)
    if schema >= 10:
        table["search"] = result["search"]
        if schema >= 11:
            table["profile"] = "loose"
        elif "FP8" in state["capture"]:
            table["fp8"] = "loose"

    if diagnostic:
        coverage["published_calls"] = 0
    else:
        publish_table(root / "lookup.json", table)
    tools = {}
    for row in state["discovery"].values():
        tools.setdefault(row["backend"], Counter())[row["status"]] += 1
    finished = "aggregate" if "parent" in registration else "linear"
    incomplete = [p for p, rec in state["capture"].items() if schema >= 9
                  and len(rec["groups"]) == rec["request"]["observed_contracts"] and p not in state[finished]]
    result.update(execution=state["execution"], incomplete=incomplete, decisions=decisions,
                  entries=len(table["entries"]), tools=tools, coverage=coverage,
                  runtime_matches=runtime_id() == table["runtime"])
    if schema >= 11 or (schema == 10 and "FP8" in state["capture"]):
        limits = strict_policy(cfg["measurement"])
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
    if points:
        from .evaluation.points import dashboard
        result["dashboard"] = dashboard(state, table)
    if linear:
        result["linear_core"] = {name: state[name] for name in ("aggregate", "linear")}
    return result


def execute_table(root, *, strict=False):
    import torch
    from .runtime import Table
    reg = verified_registration(root)
    table = Table(root / ("lookup.strict.json" if strict else "lookup.json"))
    if reg["schema"] >= 15:
        for entry in table.entries.values():
            table.bind(entry["contract"])
        return dict(bound=len(table.entries))
    state = index(root)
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


def _stage(root, p, stage):
    cmd = [sys.executable, "-B", "-m", "l1_autotune.pipeline", str(root), p, stage]
    started = monotonic()
    result = subprocess.run(cmd, stdout=sys.stderr)
    append(root, "stage_time", stage=stage, precision=p, seconds=monotonic() - started, exit=result.returncode)
    if result.returncode:
        append(root, "worker_error", precision=p, stage=stage, exit=result.returncode)
    return result.returncode


def _guided(root, reg, decision):
    state = index(root)
    guidance.restore(reg, state)
    if decision is not None:
        guidance.decide(root, reg, state, decision)
    settled = "review_decision" in state
    if not settled and "review_ready" in state:
        return guidance.review(root, reg, state)
    if "pool_frozen" not in state:
        stage = "supplement" if settled else "discover"
        for p in reg["config"]["precisions"]:
            record = state["capture"].get(p)
            if record and not any(key in record["groups"] for key, *_ in guidance.tasks(reg, state, settled)):
                continue
            if _stage(root, p, stage):
                raise RuntimeError(f"{p} {stage} interrupted. Resume this run.")
            state = index(root)
        if next(guidance.tasks(reg, state, settled), None):
            raise RuntimeError("incomplete discovery, resume before competition")
        if not settled:
            append(root, "review_ready", pool=guidance.pool(state))
            return guidance.review(root, reg, state)
        append(root, "pool_frozen", pool=guidance.pool(state), decision=digest(state["review_decision"]))


def run(root, *, resume=False, decision=None):
    registration = verified_registration(root)
    cfg = registration["config"]
    ceiling = registration.get("guided", {}).get("ceiling", cfg)
    if registration.get("schema") not in (15, 16) and not (registration.get("schema") == 13 and "parent" in registration):
        raise ValueError("resume archived runs using their registered source snapshot")
    if decision is not None and "guided" not in registration:
        raise ValueError("compete expects a guided discovery")
    if resume and (code_id(core=True) != registration["code"] or not _same_environment(hardware.probe(ceiling), registration["environment"])
                   or llama.assets(cfg) != registration["assets"]):
        raise ValueError("code, tools, device or model changed. Use a new run.")
    print(root, flush=True, file=sys.stderr)
    if "guided" in registration:
        report = _guided(root, registration, decision)
        if report is not None:
            return report
    stages = {"inspect": ("inspect",), "functional": ("discover", "validate")}.get(
        registration.get("mode"), ("search",))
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
                done = "aggregate"
                if not keys or (p in state[done] and p in strict_view(
                        state, strict_policy(cfg["measurement"], p), precisions=[p])[done]):
                    continue
            _stage(root, p, stage)
    return verify(root, publish=True)


if __name__ == "__main__":
    path, precision, phase = sys.argv[1:]
    if precision == "FP8":
        from .backends import cublaslt
        cublaslt.WORKER_HINTS = True
    try:
        _worker(Path(path), precision, phase)
    except Exception as exc:
        append(Path(path), "stage_error", precision=precision, stage=phase,
               reason=f"{type(exc).__name__}: {exc}"[:1600])
        raise
