"""Reference a matching subset of an earlier guided discovery, before selection."""
import os
from pathlib import Path

from . import guidance, records
from .contracts import file_hash


def receipts(root, source):
    parent = (root / source["root"]).resolve()
    if file_hash(parent / "results.jsonl") != source["ledger"]:
        raise ValueError("source discovery ledger changed")
    keys = set(source["batches"])
    for row in records.rows(parent):
        if row["event"] == "capture" and row["key"] in source["summary"]["precisions"]:
            yield row
        elif row.get("key") in keys and row.get("backend") != "model":
            yield row


def matching_batches(reg, old, captures):
    """Match by physical problem and resolved options, keeping earlier phase receipts."""
    from .backends.cutlass import SPLIT_FIELDS
    keys, prefixes, phases = set(), {}, {}
    common = guidance.tools(reg).keys() & guidance.tools(old).keys()
    for capture in captures:
        for group in capture["groups"].values():
            op = group["contract"]
            for name in common:
                current = guidance.batches(reg, op, name)
                previous = guidance.batches(old, op, name)
                if not current or not previous:
                    continue
                if current.keys() != previous.keys():
                    native = reg["guided"].get("native", {}).get(name)
                    if name != "cutlass" or not native:
                        raise ValueError(f"different discovery strategy: {name} {op['precision']} {op['phase']}")
                    before, after = next(iter(previous.values())), next(iter(current.values()))
                    guidance._delta(name, op, before, after)
                    for axis in SPLIT_FIELDS:
                        if set(after[axis]) - set(before[axis]) - set(native[axis]):
                            raise ValueError("use the review policy for new extension splits")
                    prefixes.setdefault(guidance.installed_key(op, after), {}).update(previous)
                    for key in previous:
                        phases.setdefault(key, set()).add(op["phase"])
                keys.update(previous)
    shared = {k for prefix in prefixes.values() if len(prefix) > 1 for k in prefix}
    return keys, prefixes, {k: sorted(phases[k]) for k in shared}


def attach(root, reg, parent):
    from .pipeline import _same_environment
    old = records.verified_registration(parent)
    if "guided" not in old or "guided" not in reg or "discovery_source" in old:
        raise ValueError("expected an original guided discovery")
    def facts(r):
        return {k: v for k, v in r["environment"].items() if k != "precision_scope"}
    if (not _same_environment(facts(old), facts(reg)) or old["runtime"] != reg["runtime"]
            or old["assets"] != reg["assets"]):
        raise ValueError("different device, tools, runtime or model inputs")
    cfg = reg["config"]
    for field in ("model", "load", "search", "workspace_mib", "allow_fp8_fast_accum",
                  "families", "calibration_sizes", "limit_per_family_phase", "merged_projections"):
        if old["config"].get(field) != cfg.get(field):
            raise ValueError(f"different discovery workload: {field}")
    state = records.index(parent)
    if ("review_ready" not in state or "review_decision" in state
            or guidance.pool(state) != state["review_ready"]["pool"]):
        raise ValueError("source must be awaiting its first review")

    precisions = [p for p in cfg["precisions"] if p in state["capture"]]
    keys, prefixes, phases = matching_batches(reg, old, (state["capture"][p] for p in precisions))
    if not keys:
        raise ValueError("no matching discovery batches")
    files = {}
    for p in precisions:
        for item in state["capture"][p]["models"].values():
            if item:
                files.update(item["sha256"])
    for key in keys:
        for item in state["discovery"][key]["implementations"]:
            files.update(item["sha256"])
    seconds = {}
    for row in records.rows(parent):
        if row["event"] == "stage_time" and row["stage"] == "discover":
            p = row["precision"]
            seconds[p] = seconds.get(p, 0.) + row["seconds"]
        if row["event"] == "profiler" and row["key"] in keys and row.get("sha256"):
            files[row["csv"]] = row["sha256"]
    if old.get("cutlass_build", {}).get("available"):
        build = old["cutlass_build"]
        for filename, tag in (("native_gemm.so", "library_sha256"), ("cutlass_profiler", "profiler_sha256")):
            files["artifacts/cutlass/" + filename] = build[tag]
        reg["cutlass_build"] = build

    # Only link immutable, hashed files. Further searches write to the new run.
    for name, expected in files.items():
        if Path(name).is_absolute() or ".." in Path(name).parts or file_hash(parent / name) != expected:
            raise ValueError(f"invalid source artifact: {name}")
        dst = root / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.symlink_to(os.path.relpath(parent / name, dst.parent))
    ledger = file_hash(parent / "results.jsonl")
    summary = dict(precisions=precisions, reused_batches=len(keys), linked_files=len(files),
                   source_stage_seconds=seconds, source_ledger=ledger)
    reg["discovery_source"] = dict(root=os.path.relpath(parent, root), ledger=ledger, prefixes=prefixes,
                                   extension_phases=phases, code=old["code"], batches=sorted(keys), summary=summary)
