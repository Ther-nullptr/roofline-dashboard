"""Shared GPU smoke. Only native tools may benchmark, never rank or publish here."""
from collections import Counter

from ..backends import Context, Unsupported
from ..contracts import physical
from ..discovery import discover, discovery_key
from ..records import append, rows
from ..runtime import Bound, check_files, identity
from .numerics import Reference
from .timing import capture


def exercise(root, registration, state, key, group, stage):
    cfg, op = registration["config"], group.op
    saved = state["discovery"]
    first, args = next(iter(group.samples.items()))
    if stage == "discover":
        for name in cfg["tools"]:
            try:
                discover(root, op, args, name, registration, saved)
            except Exception as exc:
                append(root, "tool_error", key=key, backend=name, reason=str(exc))
        return

    # The second process has recollected and fingerprinted the same real inputs.
    # It loads every export directly. There is no discovery on this path.
    policy = cfg["measurement"]
    refs = {tag: Reference(op, sample, policy) for tag, sample in group.samples.items()}
    ctx = Context(root, registration["environment"]["device"], {}, None)

    def check(data):
        info = dict(key=key, backend=data["backend"], id=identity(data), source=data["source"])
        if (key, info["id"], info["source"]) in state["validation"]:
            return
        try:
            binding = Bound(op, data, ctx)
            run = capture(binding, args, refs[first], policy["warmup"])
            numeric = {tag: run.numeric if tag == first else refs[tag].check(binding, sample)
                       for tag, sample in group.samples.items()}
            append(root, "validated", **info, numeric=numeric, graph_input=first)
        except Exception as exc:
            append(root, "validation_error", **info, reason=f"{type(exc).__name__}: {exc}"[:1600])

    if group.baseline:
        check(group.baseline)
    for name, opts in cfg["tools"].items():
        try:
            batch = saved.get(discovery_key(physical(op, name), name, opts))
        except Unsupported:
            continue
        if batch:
            for data in batch["implementations"]:
                check(data)


def summary(root, registration, state):
    tools, failures, validated = {}, Counter(), Counter()
    for row in state["discovery"].values():
        tools.setdefault(row["backend"], Counter())[row["status"]] += 1
        if row["status"] in ("error", "timeout", "budget_exhausted", "missing"):
            failures[row["status"]] += 1
    for row in rows(root):
        if row["event"].endswith("_error"):
            failures[row["event"]] += 1
    # A stopped smoke can already have a complete capture. Account for the
    # requested tools and exported programs separately from successful checks.
    levels = {}
    for capture_row in state["capture"].values():
        for key, group in capture_row["groups"].items():
            required = [group["baseline"]] if group["baseline"] else []
            for name, opts in registration["config"]["tools"].items():
                try:
                    native = physical(group["contract"], name)
                except Unsupported:
                    continue
                batch = state["discovery"].get(discovery_key(native, name, opts))
                if batch is None:
                    failures["missing_discovery"] += 1
                    continue
                required.extend(batch["implementations"])
            for data in required:
                row = state["validation"].get((key, identity(data), data["source"]))
                if not row:
                    failures["missing_validation"] += 1
                elif row["event"] == "validated":
                    if (row["numeric"].keys() != set(group.get("representatives", group["inputs"]))
                            or row["graph_input"] not in group["inputs"] or row["backend"] != data["backend"]):
                        raise ValueError("inconsistent functional validation")
                    check_files(root, data)
                    if data["source"] != "baseline":
                        name = data["backend"]
                        validated[name] += 1
                        levels.setdefault(name, Counter())[data["config"].get("level", data["source"])] += 1
    missing = sorted(set(registration["config"]["precisions"]) - state["capture"].keys())
    return dict(run=str(root), mode="functional", missing=missing, tools=tools,
                validated=validated, sources=levels, failures=failures)
