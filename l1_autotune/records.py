"""One append-only record stream per experiment. lookup.json is derived from it."""
import json
from pathlib import Path
import time

from .contracts import encode, file_hash, digest


def code_id(*, core=False):
    # Experiments keep their own complete snapshot. The core consumes the
    # resolved configuration in registration.json, never the template again.
    root = Path(__file__).resolve().parent
    return digest({str(p.relative_to(root)): file_hash(p) for p in sorted(root.rglob("*"))
                   if p.suffix in (".py", ".cpp", ".cu", ".h", ".json")
                   and p.relative_to(root).parts[0] != "tests"
                   and not (core and p.relative_to(root).parts[0] in ("experiments", "configs"))})


def read_registration(root):
    return json.loads((root / "registration.json").read_text())


def verified_registration(root):
    registration = read_registration(root)
    first = next(rows(root), {})
    if first.get("event") != "registered" or first.get("registration") != digest(registration):
        raise ValueError("registration changed")
    return registration


def append(root, event, **details):
    row = dict(event=event, time_ns=time.time_ns(), **details)
    line = encode(row)
    with (root / "results.jsonl").open("a") as fh:
        fh.write(line + "\n")
    return row


def rows(root, offset=0):
    with (root / "results.jsonl").open("rb") as fh:
        fh.seek(offset)
        for line in fh:
            row = json.loads(line)
            yield row
            if row["event"] == "reuse_discovery":
                from .reuse import receipts
                yield from receipts(root, verified_registration(root)["discovery_source"])


def bind_choices(state, key, loose, strict):
    """Keep the independent replay for each selected binary, even when it changes profiles."""
    formal = state["formal"][key]
    formal.update(selection=loose, strict_selection=strict)
    previous = [state[name].pop(key, None) for name in ("replay", "strict_replay")]
    for row in filter(None, previous):
        if row["id"] == loose["selected"]:
            state["replay"][key] = row
        elif row["id"] == strict["selected"]:
            state["strict_replay"][key] = row


def apply_backfill(state, row):
    key, profile = row["key"], row["profile"]
    formal = state["formal"][key]
    if "reserve" in row:
        item = row["reserve"]
        uid = item["id"]
        formal["finalists"][uid] = item["implementation"]
        formal["checks"][uid] = item["checks"]
        formal["timing"]["samples_ms"][uid] = item["samples"]
        formal["excluded"][profile].extend(item["excluded"])
        formal.setdefault("reserves", {})[uid] = profile
    formal.setdefault("backfills", {}).setdefault(profile, []).append(row)
    formal["strict_selection" if profile == "strict" else "selection"] = row["choice"]
    bind_choices(state, key, formal["selection"], formal["strict_selection"])


def index(root):
    saved = dict(qualification_s=0., capture={}, discovery={}, shortlist={}, formal={}, validation={})
    for row in rows(root):
        if row["event"] == "registered" and row.get("schema", 1) < 15:
            for event in ("replay", "execution", "aggregate", "linear"):
                saved[event], saved["strict_" + event] = {}, {}
        elif row["event"] in ("review_ready", "review_decision", "pool_frozen"):
            saved[row["event"]] = row
        elif row["event"] == "inherit":
            from .evaluation.reselect import inherit
            saved = inherit(verified_registration(root))
        elif row["event"] == "backfill":
            apply_backfill(saved, row)
        elif row["event"] == "qualification_pass":
            saved["qualification_s"] += row["seconds"]
        elif row["event"] in ("validated", "validation_error"):
            saved["validation"][row["key"], row["id"], row["source"]] = row
        elif row["event"] in saved:
            if row["event"] == "shortlist":
                saved["qualification_s"] += row.get("seconds", 0)
            saved[row["event"]][row["key"]] = row
    return saved


def strict_view(state, limits, *, precisions=None):
    """Use each precision's own winners, replay evidence and model intervals."""
    from .evaluation.numerics import passes, strict_policy
    view = dict(state)
    for name in ("formal", "replay", "execution", "aggregate", "linear"):
        view[name] = dict(state[name])
    profiles = state["capture"] if precisions is None else precisions
    for p in profiles:
        active = strict_policy(limits, p) if "strict_relative_l2" in limits else limits
        same_model = True
        for key, group in state["capture"][p]["groups"].items():
            op = group["contract"]
            if op["family"] != "matrix":
                continue
            formal = state["formal"].get(key)
            if not formal:
                view["replay"].pop(key, None)
                if not op.get("calibration"):
                    same_model = False
                continue
            pick = formal["strict_selection"]
            view["formal"][key] = dict(formal, selection=pick)
            shared = pick["selected"] == formal["selection"]["selected"]
            replay = state["replay" if shared else "strict_replay"].get(key)
            if replay and pick["selected"] and passes(replay["numeric"], active):
                view["replay"][key] = replay
            else:
                view["replay"].pop(key, None)
            if not op.get("calibration") and (not shared or key not in view["replay"]):
                same_model = False
        execution = state["execution"].get(p)
        if same_model and execution and passes(execution["worst"], active):
            continue
        for name in ("execution", "aggregate", "linear"):
            view[name].pop(p, None)
            if p in state["strict_" + name]:
                view[name][p] = state["strict_" + name][p]
    return view
