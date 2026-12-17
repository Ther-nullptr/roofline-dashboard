"""Compare only implementations actually exported by a tool, plus the model."""
from collections import defaultdict
from statistics import median

from ..backends import Context
from ..contracts import digest
from ..discovery import discover
from ..records import append
from ..runtime import Bound, identity
from .numerics import Reference
from .timing import Timer, adjudicate, capture, screen_ratio, select_winner


def scheduler(cfg):
    if cfg.get("stream_k"):
        return "stream_k"
    if cfg.get("parallel"):
        return "parallel_split_k"
    return "serial_split_k" if cfg.get("split", 1) > 1 else "ordinary"


def screen_order(rank, tie):
    """Within a paired near-tie, prefer the lower measured median."""
    rows = sorted(rank)
    result = []
    start = 0
    while start < len(rows):
        end = start + 1
        while end < len(rows) and rows[end][0] * (1 - tie) <= rows[start][0]:
            end += 1
        result.extend(i for _, _, i in sorted(rows[start:end], key=lambda x: x[1]))
        start = end
    return result


def defer(policy, profiler_ms, best_ms, accepted):
    """Defer only after a measured, valid front exists. Ties are never cut by rank."""
    return (accepted >= policy["per_tool"] and profiler_ms is not None and
            profiler_ms * (1 - policy["tie"]) > best_ms)


def screen(root, key, data, binding, group, timer, refs, cutoff=None):
    policy = timer.policy
    first, args = next(iter(group.samples.items()))
    base, candidate = identity(group.baseline), identity(data)
    numeric = {tag: refs[tag].check(binding, inputs) for tag, inputs in group.samples.items()}
    run = capture(binding, args, refs[first], policy["warmup"])
    trial = timer.measure({base: timer.anchor, candidate: run}, "screen", cutoff=cutoff)
    return append(root, "screen", key=key, backend=data["backend"], source=data["source"],
                  id=candidate, input=first, numeric=numeric, timing=trial)


def compete(root, registration, saved, key, group):
    import torch
    cfg, device = registration["config"], registration["environment"]["device"]
    policy = cfg["measurement"]
    op = group.op
    refs = {tag: Reference(op, args, policy) for tag, args in group.samples.items()}
    first, args = next(iter(group.samples.items()))
    ctx = Context(root, device, {}, None)

    base = identity(group.baseline)
    for tag, inputs in group.samples.items():
        refs[tag].check(group.control, inputs)
    anchor = capture(group.control, args, refs[first], policy["warmup"])
    timer = Timer(device, op["phase"], anchor, policy)
    rankings, leaders = defaultdict(list), defaultdict(list)
    receipts, best_ms, deferred = {}, {}, defaultdict(list)
    seen = {base}
    for name in cfg["tools"]:
        try:
            batch = discover(root, op, args, name, registration, saved)
        except Exception as e:
            append(root, "tool_error", key=key, backend=name, reason=f"{type(e).__name__}: {e}"[:1000])
            continue
        append(root, "participation", key=key, backend=name, discovery=batch["key"],
               status=batch["status"], offered=len(batch["implementations"]))
        for data in batch["implementations"]:
            candidate = identity(data)
            info = dict(key=key, backend=name, source=data["source"], id=candidate)
            if candidate in seen:
                append(root, "duplicate", **info)
                continue
            seen.add(candidate)
            try:
                route = (name, bool(data["config"].get("fast_accum")))
                cutoff = None
                adaptive = cfg["adaptive_screen"] and name in ("cutlass", "cutlass_evt")
                ms = batch.get("profiler_ms", {}).get(candidate)
                if adaptive:
                    lane = (route, scheduler(data["config"]), data["config"].get("transpose"),
                            data["config"].get("output_order"))
                    times = leaders[lane]
                    # Decode's L2 sweep differs from the Profiler's internal cache boundary.
                    if op["phase"] == "prefill" and defer(policy, ms, best_ms.get(lane, float("inf")), len(times)):
                        deferred[route].append(candidate)
                        continue
                    if len(times) >= policy["per_tool"]:
                        cutoff = (base, candidate, times[-1] / (1 - policy["tie"]))
                receipt = screen(root, key, data, Bound(op, data, ctx), group, timer, refs, cutoff)
                trial = receipt["timing"]
                ratio = screen_ratio(trial["samples_ms"], base, candidate)
                if adaptive and not trial.get("shortened"):
                    if ms is not None:
                        best_ms.setdefault(lane, ms)
                    times.append(ratio)
                    times.sort()
                    del times[policy["per_tool"]:]
                rankings[route].append((ratio, median(trial["samples_ms"][candidate]), candidate))
                receipts[candidate] = digest(receipt)
            except Exception as e:
                append(root, "rejected", **info, numeric=getattr(e, "evidence", None),
                       reason=f"{type(e).__name__}: {e}"[:1000])
                if isinstance(e, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
    append(root, "shortlist", key=key, precision=op["precision"], screen_sha256=receipts,
           deferred=sum(map(len, deferred.values())),
           ranks=[screen_order(rank, policy["tie"]) + deferred[route] for route, rank in rankings.items()])


def formal(root, registration, key, group, captured, shortlist, qualified):
    if group.error or group.verified != len(group.calls):
        raise ValueError(group.error or "incomplete qualification")
    device = registration["environment"]["device"]
    policy = registration["config"]["measurement"]
    op, base = group.op, identity(group.baseline)
    ctx = Context(root, device, {}, None)
    refs = {tag: Reference(op, args, policy) for tag, args in group.samples.items()}
    base_checks = {tag: refs[tag].check(group.control, a) for tag, a in group.samples.items()}
    first, args = next(iter(group.samples.items()))

    def graph(binding):
        return capture(binding, args, refs[first], policy["warmup"])

    anchor = graph(group.control)
    timer = Timer(device, op["phase"], anchor, policy)
    finalists = {base: group.baseline}
    runners = {base: anchor}
    screen_sha256 = {}
    for i, data in qualified.items():
        try:
            runners[i] = graph(Bound(op, data, ctx))
        except Exception as exc:
            append(root, "rejected", key=key, stage="formal", id=i, backend=data["backend"],
                   reason=f"{type(exc).__name__}: {exc}"[:1000])
            continue
        finalists[i] = data
        screen_sha256[i] = shortlist["screen_sha256"][i]
    row = dict(precision=op["precision"], input=first, baseline=base,
           capture_sha256=digest(captured), screen_sha256=screen_sha256,
           checks={i: group.numeric[i] for i in finalists},
           numeric=base_checks, finalists=finalists)
    for attempt in range(policy["drift_retries"] + 1):
        row["timing"] = timer.measure(runners, "formal")
        choice = select_winner(row, op, policy)
        if choice["status"] != "anchor_drift" or attempt == policy["drift_retries"]:
            break
        append(root, "drift_retry", key=key, timing=row["timing"], decision=choice)
    append(root, "formal", key=key, **row, selection=choice)


def replay(root, registration, key, group, formal):
    policy = registration["config"]["measurement"]
    if group.error or group.verified != len(group.calls):
        raise ValueError(group.error or "not all real inputs passed")
    base = identity(group.baseline)
    if formal["baseline"] != base or formal["finalists"][base] != group.baseline:
        raise ValueError("model baseline changed")
    winner = formal["selection"]["selected"]
    if group.failed:
        append(root, "replay_rejected", key=key, id=winner, failure=group.failed[winner])
        raise ValueError(f"winner failed independent replay: {group.failed[winner]}")
    binding = group.control if winner == base else group.finalists[winner]

    def measure(args):
        ref = Reference(group.op, args, policy)
        anchor = capture(group.control, args, ref, policy["warmup"])
        run = anchor if winner == base else capture(binding, args, ref, policy["warmup"])
        timer = Timer(registration["environment"]["device"], group.op["phase"], anchor, policy)
        return timer.measure({winner: run}, "replay")

    for attempt in range(policy["drift_retries"] + 1):
        trial = measure(group.samples[formal["input"]])
        choice = adjudicate(formal, trial, registration, group.op, {})
        if choice["status"] not in ("anchor_drift", "winner_drift") or attempt == policy["drift_retries"]:
            break
        append(root, "drift_retry", key=key, timing=trial, decision=choice)
    extra = {}
    if choice["selected"] and group.op["family"] == "matrix":
        extra = {tag: measure(args) for tag, args in group.samples.items() if tag != formal["input"]}
    append(root, "replay", key=key, verified=group.verified, timing=trial, decision=choice,
           checks={winner: group.numeric[winner]}, additional_inputs=extra, formal_sha256=digest(formal))
