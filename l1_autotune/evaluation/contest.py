"""Keep native rankings, time qualified candidates together and replay only the winner."""
from ..backends import Context
from ..discovery import discover
from ..records import append
from ..runtime import Bound, identity
from .numerics import Reference, eligible_ids, strict_policy
from .timing import Timer, capture, selection, stability


def scheduler(cfg):
    if cfg.get("stream_k"):
        return "stream_k"
    if cfg.get("parallel"):
        return "parallel_split_k"
    return "serial_split_k" if cfg.get("split", 1) > 1 else "ordinary"


def compete(root, registration, saved, key, group):
    args = next(iter(group.samples.values()))
    ranks, discoveries = [], []
    for name in registration["config"]["tools"]:
        try:
            batch = discover(root, group.op, args, name, registration, saved)
        except Exception as exc:
            append(root, "tool_error", key=key, backend=name, reason=str(exc)[:1000])
            continue
        rank = list(dict.fromkeys(map(identity, batch["implementations"])))
        if rank:
            ranks.append(rank)
            discoveries.append(batch["key"])
    if group.op["family"] != "matrix":
        ranks.append([identity(group.baseline)])
    return append(root, "shortlist", key=key, ranks=ranks, discoveries=discoveries)


def formal(root, registration, key, group, qualified):
    op = group.op
    device, policy = registration["environment"]["device"], registration["config"]["measurement"]
    first, args = next(iter(group.samples.items()))
    ctx = Context(root, device, {}, None)
    fixed = len(qualified) == 1 and next(iter(qualified.values()))["backend"] == "model"
    timing = dict(samples_ms={})
    extra = {}
    if fixed:
        choice = dict(status="fixed_operator", selected=next(iter(qualified)))
    else:
        if qualified:
            ref = Reference(op, args, policy)
            runners = {i: capture(Bound(op, c, ctx), args, ref, policy["warmup"]) for i, c in qualified.items()}
            timing = Timer(device, op["phase"], policy).measure(runners, "formal")
        if op["family"] == "matrix":
            choice, extra["strict_selection"] = matrix_selections(timing, group.numeric, group.calls, policy, op["precision"])
        else:
            choice = select_profile(timing, qualified, policy)
    return append(root, "formal", key=key, precision=op["precision"], input=first,
                  nominees=group.nominees, tested=group.tested, **extra,
                  finalists=qualified, checks=group.numeric, timing=timing, selection=choice)


def select_profile(timing, ids, policy):
    return selection({i: timing["samples_ms"][i] for i in ids}, policy["tie"])


def matrix_selections(timing, checks, calls, policy, precision=None):
    loose = eligible_ids(checks, calls, policy)
    strict = eligible_ids(checks, calls, strict_policy(policy, precision))
    choice = select_profile(timing, loose, policy)
    return choice, choice if strict == loose else select_profile(timing, strict, policy)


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
