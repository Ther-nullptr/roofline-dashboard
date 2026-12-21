"""Two agent decisions. Tool workers and the contest share the same batch plan."""
from collections import Counter, defaultdict

from . import policy
from .contracts import DEFAULT, digest, physical
from .discovery import discover, discovery_key, remaining_budget
from .records import append, rows


def setup(ceiling, plan, reserve_s):
    if not (plan.get("tools") or plan.get("budget")):
        raise ValueError("supply an initial tool scope or budget in --policy")
    cfg = policy.apply(ceiling, plan)
    total = cfg["budget"]["search_s"]
    if reserve_s is None:
        reserve_s = total // 2
    if not 0 <= reserve_s < total:
        raise ValueError("reserve-s must be less than search_s and nonnegative")
    settings = dict(ceiling=ceiling, plan=plan, reserve_s=reserve_s)
    if ceiling["search"] == "guided_extended":
        defaults = policy.read_object(DEFAULT)["tools"]
        settings["native"] = {k: defaults[k] for k in ceiling["tools"] if k in defaults}
    return cfg, settings


def _delta(name, op, before, after):
    """Only backends that can identify the unvisited portion may extend a batch."""
    if name == "cutlass":
        from .backends.cutlass import SPLIT_AXIS, SPLIT_FIELDS
        axis = SPLIT_AXIS.get(op["precision"])
        axes = (axis, "stream_k_splits") if axis else ()
        if any(set(before[k]) - set(after[k]) for k in axes):
            raise ValueError("supplement must retain previous splits")
        fields = SPLIT_FIELDS | {"_extension_axes"}
        changed = any(set(after[k]) - set(before[k]) for k in axes)
    elif name == "cublaslt" and before.get("custom_find"):
        fields = ("max_checks",)
        changed = after["max_checks"] > before["max_checks"]
    else:
        fields, changed = (), False
    for k in (before.keys() | after.keys()) - set(fields) - {"timeout_s"}:
        if before.get(k) != after.get(k):
            raise ValueError(f"cannot resume {name}.{k} without repeating discovery")
    return changed


def _options(reg, op, name, scope, initial):
    probe = reg["environment"]["tools"][name]
    opts, status = None, "excluded"
    if name in scope:
        opts, status, _ = policy.resolve(op, scope[name], probe)
        if status == "excluded":
            opts = None
    base = reg["guided"].get("native", {}).get(name)
    if base and (initial or opts is not None):
        limit, status, _ = policy.resolve(op, tools(reg)[name], probe)
        opts = None if status == "excluded" else policy.with_native(name, base, limit, opts)
    return opts, status


def _covered(name, options):
    """A physical problem can have prior receipts from both phases."""
    merged = dict(options[-1])
    if name == "cutlass" and len(options) > 1:
        from .backends.cutlass import SPLIT_FIELDS
        for field in SPLIT_FIELDS:
            merged[field] = sorted({x for opts in options for x in opts[field]})
    return merged


def installed_key(op, opts):
    # Phase-specific tuning of additional templates must not split an installed-library repair.
    installed = {k: v for k, v in opts.items() if k != "_extension_axes"}
    return digest([discovery_key(physical(op, "cutlass"), "cutlass"), installed, []])


def batches(reg, op, name):
    """Map a physical problem to distinct, reusable discovery receipts."""
    initial_tools = reg["config"]["tools"]
    native = physical(op, name)
    if "guided" not in reg:
        opts = initial_tools[name]
        return {discovery_key(native, name, opts): opts}
    result = {}
    key = discovery_key(native, name)
    for initial, scope in ((True, initial_tools), (False, reg.get("supplement", {}))):
        opts, status = _options(reg, op, name, scope, initial)
        if opts is None:
            continue
        if initial and name == "cutlass" and "discovery_source" in reg:
            prefixes = reg["discovery_source"].get("prefixes", {})
            result.update(sorted(prefixes.get(installed_key(op, opts), {}).items()))
            if result:
                opts.pop("_extension_axes", None)
        if result:
            if status != "eligible" or not _delta(name, op, _covered(name, list(result.values())), opts):
                continue
        uid = digest([key, opts, list(result)])
        result[uid] = opts
    return result


def tools(reg):
    return reg.get("guided", {}).get("ceiling", reg["config"])["tools"]


def candidates(reg, op, batch):
    """Share installed bindings across matching phases, keeping extra templates in their original phase."""
    items = batch["implementations"]
    phases = reg.get("discovery_source", {}).get("extension_phases", {}).get(batch.get("key"))
    if phases and op["phase"] not in phases:
        return [i for i in items if not i["config"].get("embedded") and not i["config"].get("schedule_variant")]
    return items


def tasks(reg, state, supplement):
    for record in state["capture"].values():
        for key, group in record["groups"].items():
            op = group["contract"]
            for name in (reg.get("supplement", {}) if supplement else tools(reg)):
                work = batches(reg, op, name)
                if not work:
                    continue
                uid = next(reversed(work))
                if uid not in state["discovery"]:
                    yield key, name, uid, work


def collect(root, reg, state, groups, supplement):
    saved = state["discovery"]
    lt_records = None
    for key, name, uid, work in tasks(reg, state, supplement):
        if key not in groups:
            continue
        group = groups[key]
        opts = work[uid]
        extra = {}
        if len(work) > 1:
            previous = list(work)[:-1]
            prior = previous[-1]
            extra = dict(_previous=saved[prior], _previous_options=_covered(name, [work[k] for k in previous]))
            if name == "cutlass":
                extra["_native_only"] = not supplement
                if len(previous) > 1:
                    extra["_previous"] = dict(implementations=[
                        item for k in previous for item in saved[k]["implementations"]])
            if name == "cublaslt":
                if lt_records is None:
                    lt_records = defaultdict(list)
                    for row in rows(root):
                        if row["event"] in ("heuristic", "custom_find", "lt_fast_accum", "lt_combinations"):
                            lt_records[row["key"]].append(row)
                extra["_lt_records"] = lt_records[prior]
        discover(root, group.op, next(iter(group.samples.values())), name, reg, saved,
                 batch=(uid, opts, extra))


def pool(state):
    return digest({k: digest(v["implementations"]) for k, v in state["discovery"].items()})


def restore(reg, state):
    if "guided" not in reg:
        return
    decision = state.get("review_decision")
    if decision:
        plan = decision["plan"]
        if "budget" in plan:
            raise ValueError("the total budget is already registered")
        cfg = policy.apply(reg["guided"]["ceiling"], plan)
        reg["supplement"] = cfg["tools"] if "tools" in plan else {}
    if "pool_frozen" in state:
        frozen = state["pool_frozen"]
        if frozen["pool"] != pool(state) or frozen["decision"] != digest(decision):
            raise ValueError("candidate pool or review decision changed")


def decide(root, reg, state, plan):
    if "review_ready" not in state or "review_decision" in state:
        raise ValueError("expected a discovery awaiting review")
    if pool(state) != state["review_ready"]["pool"]:
        raise ValueError("discovery changed since review")
    restore(reg, dict(state, review_decision=dict(plan=plan)))
    # Resolve all requested groups before appending the one review decision.
    if reg["supplement"] and not list(tasks(reg, state, True)):
        raise ValueError("no new scope in supplement, omit tools to proceed")
    state["review_decision"] = append(root, "review_decision", plan=plan)


def review(root, reg, state):
    """Give the agent costs and coverage only. Never expose ranked descriptors."""
    from .evaluation.audit import _tool_stats
    stats, *_ = _tool_stats(root, state, reg, False, False)
    gaps, catalogs = defaultdict(Counter), defaultdict(list)
    for row in rows(root):
        if row["event"] in ("capability_gap", "mode_error", "compile_failure", "generation_failure"):
            gaps[row["key"]][row.get("reason") or row["event"]] += 1
        if row["event"] == "catalog":
            catalogs[row["key"]].append({k: row[k] for k in ("registered", "parallel_ready", "sha256")})
    groups = []
    for capture in state["capture"].values():
        for group in capture["groups"].values():
            op = group["contract"]
            item = {k: op[k] for k in ("precision", "phase", "family", "m", "n", "k", "workspace")}
            item.update(calibration=op.get("calibration"), calls=len(group["calls"]), tools={})
            for name in tools(reg):
                work = batches(reg, op, name)
                item["tools"][name] = entries = []
                for uid in work:
                    batch = state["discovery"].get(uid)
                    if batch is None:
                        entries.append(dict(key=uid, status="pending"))
                        continue
                    entries.append(dict(key=uid, status=batch["status"], reason=batch["reason"],
                                        exported=len(candidates(reg, op, batch)), seconds=batch["seconds"],
                                        counts=stats[uid], gaps=gaps[uid]))
                    if catalogs[uid]:
                        entries[-1]["catalogs"] = catalogs[uid]
                if not entries:
                    entries.append(dict(status="excluded"))
            groups.append(item)
    remaining = remaining_budget(dict(reg, qualification_s=state["qualification_s"]), state["discovery"])
    report = dict(mode="review", run=str(root), groups=groups, remaining_s=remaining,
                  discovery_remaining_s=max(0, remaining - reg["guided"]["reserve_s"]),
                  initial=reg["guided"]["plan"], decision=state.get("review_decision", {}).get("plan"))
    if "discovery_source" in reg:
        report["reuse"] = reg["discovery_source"]["summary"]
    return report
