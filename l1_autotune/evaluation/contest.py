"""Rank exported GEMMs on common inputs and measure qualified finalists."""
from random import Random
from statistics import median
from time import monotonic

from ..backends import Context
from ..discovery import discover, remaining_budget
from ..guidance import candidates
from ..records import append
from ..runtime import Bound, identity
from .numerics import passes, Reference, eligible_ids, strict_policy
from .timing import SEEDS, Timer, capture, selection


def scheduler(cfg):
    if cfg.get("stream_k"):
        return "stream_k"
    if cfg.get("parallel"):
        return "parallel_split_k"
    return "serial_split_k" if cfg.get("split", 1) > 1 else "ordinary"


def short_trials(root, registration, op, args, candidates, deadline):
    """One representative check and five timed replays, mixed across tools."""
    import torch
    policy = registration["config"]["measurement"]
    ctx = Context(root, registration["environment"]["device"], {}, None)
    timer = Timer(ctx.device, op["phase"], policy)
    ref = Reference(op, args, policy)
    limits = strict_policy(policy, op["precision"])
    order = sorted(candidates)
    Random(SEEDS["short"]).shuffle(order)
    samples, strict, rejected = {}, [], {}
    runners = {}
    output = op["m"] * op["n"] * (2 if op["precision"] == "BF16" else 4)
    budget = torch.cuda.mem_get_info()[0] // 3
    used = 0

    def flush():
        if runners:
            samples.update(timer.measure(runners, "short")["samples_ms"])
            runners.clear()
            # Each captured graph owns a private pool. Return freed blocks before the next batch.
            torch.cuda.empty_cache()

    for uid in order:
        if monotonic() >= deadline:
            break
        item = candidates[uid]
        need = output + item["workspace"]
        if len(runners) >= 32 or used + need > budget:
            flush()
            used = 0
        try:
            runners[uid] = capture(Bound(op, item, ctx), args, ref, policy["warmup"])
        except Exception as exc:
            rejected[uid] = str(exc)[:200]
            continue
        used += need
        if passes(runners[uid].numeric, limits):
            strict.append(uid)
    flush()
    return dict(samples_ms=samples, strict=strict, rejected=rejected,
                untested=len(order) - len(samples) - len(rejected))


def _batches(root, registration, saved, key, group, args):
    if "guided" in registration:
        from ..guidance import batches, tools
        for name in tools(registration):
            for uid in batches(registration, group.op, name):
                yield saved[uid]
        return
    for name in registration["config"]["tools"]:
        try:
            yield discover(root, group.op, args, name, registration, saved)
        except Exception as exc:
            append(root, "tool_error", key=key, backend=name, reason=str(exc)[:1000])


def compete(root, registration, saved, key, group):
    args = next(iter(group.samples.values()))
    ranks, discoveries, pool = [], [], {}
    for batch in _batches(root, registration, saved, key, group, args):
        offered = {identity(c): c for c in candidates(registration, group.op, batch)}
        if offered:
            ranks.append(list(offered))
            pool.update(offered)
            discoveries.append(batch["key"])
    if group.op["family"] != "matrix":
        ranks.append([identity(group.baseline)])
    extra = {}
    if group.op["family"] == "matrix" and ranks:
        start = monotonic()
        short = short_trials(root, registration, group.op, args, pool,
                             start + remaining_budget(registration, saved))
        elapsed = monotonic() - start
        registration["qualification_s"] = registration.get("qualification_s", 0) + elapsed
        times = short["samples_ms"]
        ranks = [sorted(times, key=lambda i: (median(times[i]), i))]
        extra = dict(short=short, seconds=elapsed)
    return append(root, "shortlist", key=key, ranks=ranks, discoveries=discoveries, **extra)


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
            runners = {i: capture(Bound(op, c, ctx), args, None, policy["warmup"]) for i, c in qualified.items()}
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
