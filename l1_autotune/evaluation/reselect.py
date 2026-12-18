"""Diagnostic replay of an immutable finalist pool. No discovery or formal timing."""
from pathlib import Path

from .. import hardware, records
from ..contracts import digest, encode, file_hash, physical, read_config
from ..discovery import discovery_key
from ..models import llama
from ..runtime import identity, runtime_id
from .contest import matrix_selections
from .numerics import passes, strict_policy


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
               environment=dict(old["environment"], device=device), schema=records.SCHEMA, code=records.code_id(core=True))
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
                # A schema 13 source has already adjudicated this exact profile pair.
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
