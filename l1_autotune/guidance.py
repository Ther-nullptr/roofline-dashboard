"""Two agent decisions. Tool workers and the contest share the same batch plan."""
from collections import Counter, defaultdict

from . import policy
from .contracts import digest, physical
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
    return cfg, dict(ceiling=ceiling, plan=plan, reserve_s=reserve_s)


def _delta(name, op, before, after):
    """Only backends that can identify the unvisited portion may extend a batch."""
    if name == "cutlass":
        from .backends.cutlass import SPLIT_AXIS
        axis = SPLIT_AXIS.get(op["precision"])
        if axis and not set(before[axis]) <= set(after[axis]):
            raise ValueError("supplement must retain previous splits")
        if not set(before["stream_k_splits"]) <= set(after["stream_k_splits"]):
            raise ValueError("supplement must retain previous Stream-K splits")
        fields = (*SPLIT_AXIS.values(), "stream_k_splits")
        changed = any(set(after[k]) - set(before[k]) for k in (axis, "stream_k_splits") if k)
    elif name == "cublaslt" and before.get("custom_find"):
        fields = ("max_checks",)
        changed = after["max_checks"] > before["max_checks"]
    else:
        fields, changed = (), False
    for k in (before.keys() | after.keys()) - set(fields) - {"timeout_s"}:
        if before.get(k) != after.get(k):
            raise ValueError(f"cannot resume {name}.{k} without repeating discovery")
    return changed


def batches(reg, op, name):
    """Map a physical problem to distinct, reusable discovery receipts."""
    tools = reg["config"]["tools"]
    native = physical(op, name)
    if "guided" not in reg:
        return {discovery_key(native, name, tools[name]): tools[name]}
    result = {}
    for scope in (tools, reg.get("supplement", {})):
        if name not in scope:
            continue
        raw = scope[name]
        status, _ = policy.eligibility(op, raw, reg["environment"]["tools"][name])
        if status == "excluded":
            continue
        opts = policy.tool_options(raw, op["phase"], op["precision"])
        opts.pop("precisions", None)
        opts.pop("families", None)
        if result and (status != "eligible" or not _delta(name, op, next(iter(result.values())), opts)):
            continue
        uid = digest([discovery_key(native, name), opts, list(result)])
        result[uid] = opts
    return result


def tools(reg):
    return reg.get("guided", {}).get("ceiling", reg["config"])["tools"]


def tasks(reg, state, supplement):
    for record in state["capture"].values():
        for key, group in record["groups"].items():
            op = group["contract"]
            for name in (reg.get("supplement", {}) if supplement else reg["config"]["tools"]):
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
            prior = next(iter(work))
            extra = dict(_previous=saved[prior], _previous_options=work[prior])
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
        reg["supplement"] = cfg["tools"] if plan.get("tools") else {}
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
    pending = list(tasks(reg, state, True))
    if reg["supplement"] and not pending:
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
                                        exported=len(batch["implementations"]), seconds=batch["seconds"],
                                        counts=stats[uid], gaps=gaps[uid]))
                    if catalogs[uid]:
                        entries[-1]["catalogs"] = catalogs[uid]
                if not entries:
                    entries.append(dict(status="excluded"))
            groups.append(item)
    remaining = remaining_budget(dict(reg, qualification_s=state["qualification_s"]), state["discovery"])
    return dict(mode="review", run=str(root), groups=groups, remaining_s=remaining,
                discovery_remaining_s=max(0, remaining - reg["guided"]["reserve_s"]),
                initial=reg["guided"]["plan"], decision=state.get("review_decision", {}).get("plan"))
