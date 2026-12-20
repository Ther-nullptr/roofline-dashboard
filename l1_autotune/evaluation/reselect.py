"""Diagnostic replay of an immutable finalist pool. No discovery or formal timing."""
from pathlib import Path

from .. import hardware, records
from ..contracts import digest, encode, file_hash, physical, read_config
from ..discovery import discovery_key
from ..models import llama
from ..backends import Context
from ..records import append, apply_backfill, strict_view
from ..runtime import Bound, identity, runtime_id
from .contest import matrix_selections, select_profile
from .timing import Timer, capture, stability
from .numerics import NumericError, Reference, eligible_ids, passes, strict_policy


def register(parent, name):
    old = records.verified_registration(parent)
    if old["schema"] not in (11, 12, 13) or "parent" in old or old.get("mode") in ("inspect", "functional"):
        raise ValueError("expected an original dual-profile timing run")
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("expected a new name under runs/")
    cfg = old["config"]
    device = hardware.device()
    if (device != dict(old["environment"]["device"], uuid=device["uuid"])
            or old["runtime"] != runtime_id() or llama.assets(cfg) != old["assets"]):
        raise ValueError("device, runtime or model differs from the source")
    policy = dict(cfg["measurement"])
    for field, limit in read_config()["measurement"].items():
        if field.startswith("bf16_strict_"):
            policy.setdefault(field, limit)
    source = dict(root=str(parent), ledger=file_hash(parent / "results.jsonl"),
                  device=old["environment"]["device"]["uuid"])
    reg = dict(old, config=dict(cfg, measurement=policy), parent=source, mode="diagnostic",
               environment=dict(old["environment"], device=device), schema=13, code=records.code_id(core=True))
    root = Path("runs", name).resolve()
    root.mkdir(parents=True)
    (root / "artifacts").symlink_to(parent / "artifacts", target_is_directory=True)
    (root / "registration.json").write_text(encode(reg) + "\n")
    records.append(root, "registered", registration=digest(reg))
    records.append(root, "inherit")
    return root


def inherit(reg):
    source = reg["parent"]
    parent = Path(source["root"])
    records.verified_registration(parent)
    if file_hash(parent / "results.jsonl") != source["ledger"]:
        raise ValueError("source ledger changed")
    state = records.index(parent)
    cfg = reg["config"]
    policy = cfg["measurement"]
    lt = cfg["tools"].get("cublaslt")
    for p, captured in state["capture"].items():
        changed = set()
        for key, group in captured["groups"].items():
            op = group["contract"]
            if op["family"] != "matrix":
                continue
            f = state["formal"][key]
            if f.get("backfills"):
                # The source already adjudicated this profile pair.
                continue
            # Older qualifiers keyed Lt provenance globally. Resolve only identical tokens.
            if lt is not None:
                uid = discovery_key(physical(op, "cublaslt"), "cublaslt", lt)
                for item in state["discovery"].get(uid, {}).get("implementations", []):
                    i = identity(item)
                    if i in f["finalists"] and dict(f["finalists"][i], source=item["source"]) == item:
                        f["finalists"][i] = item
            loose, strict = matrix_selections(f["timing"], f["checks"], group["calls"], policy, p)
            for prefix, choice in (("", loose), ("strict_", strict)):
                if not op.get("calibration") and f[prefix + "selection"]["selected"] != choice["selected"]:
                    changed.add(prefix)
            records.bind_choices(state, key, loose, strict)
        for prefix, limits in (("", policy), ("strict_", strict_policy(policy, p))):
            execution = state[prefix + "execution"].get(p)
            if prefix in changed or not execution or not passes(execution["worst"], limits):
                for event in ("execution", "aggregate", "linear"):
                    state[prefix + event].pop(p, None)
    return state


def _chain(root, registration, state, p, session, prefix=""):
    from ..pipeline import _entries, _complete_model, _static_forward
    from .linear_core import measure
    from ..runtime import Table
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


def _forward_profile(root, registration, state, p, session, groups, *, strict):
    cfg = registration["config"]
    profile = "strict" if strict else "loose"
    limits = strict_policy(cfg["measurement"], p) if strict else cfg["measurement"]
    active = dict(registration, config=dict(cfg, measurement=limits))
    while True:
        view = strict_view(state, limits, precisions=[p]) if strict else state
        if p in view["aggregate"]:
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


def next_choice(formal, calls, limits, profile):
    ids = eligible_ids(formal["checks"], calls, limits)
    for row in formal.get("backfills", {}).get(profile, []):
        ids.discard(row["failed"])
    current = formal["strict_selection" if profile == "strict" else "selection"]
    ids.remove(current["selected"])
    return select_profile(formal["timing"], ids, limits)


def replay(root, registration, key, group, formal, *, strict=False):
    device, policy = registration["environment"]["device"], registration["config"]["measurement"]
    if strict:
        policy = strict_policy(policy, group.op["precision"])
    winner = formal["strict_selection" if strict else "selection"]["selected"]
    op, args = group.op, group.samples[formal["input"]]
    binding = Bound(op, formal["finalists"][winner], Context(root, device, {}, None))
    ref = Reference(op, args, policy)
    if formal["selection"]["status"] == "fixed_operator":
        numeric = ref.check(binding, args)
        timing, drift = dict(samples_ms={}), dict(performance="unmeasured")
    else:
        run = capture(binding, args, ref, policy["warmup"])
        numeric = run.numeric
        timing = Timer(device, op["phase"], policy).measure({winner: run}, "replay")
        drift = stability(formal["timing"]["samples_ms"][winner], timing["samples_ms"][winner], policy["drift"])
    return append(root, "strict_replay" if strict else "replay", key=key, id=winner, numeric=numeric, timing=timing,
                  executable=True, **drift)


def replay_parent(root, registration, state, p, session, groups):
    for key, group in groups.items():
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
