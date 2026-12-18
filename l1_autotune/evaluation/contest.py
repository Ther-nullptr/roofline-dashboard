"""Keep native rankings, time qualified candidates together and replay only the winner."""
from ..backends import Context
from ..discovery import discover
from ..records import append
from ..runtime import Bound, identity
from .numerics import Reference
from .timing import Timer, capture, selection, stability


def scheduler(cfg):
    if cfg.get("stream_k"):
        return "stream_k"
    if cfg.get("parallel"):
        return "parallel_split_k"
    return "serial_split_k" if cfg.get("split", 1) > 1 else "ordinary"


def compete(root, registration, saved, key, group):
    args = next(iter(group.samples.values()))
    ranks = []
    for name in registration["config"]["tools"]:
        try:
            batch = discover(root, group.op, args, name, registration, saved)
        except Exception as exc:
            append(root, "tool_error", key=key, backend=name, reason=str(exc)[:1000])
            continue
        rank = list(dict.fromkeys(map(identity, batch["implementations"])))
        if rank:
            ranks.append(rank)
    if group.op["family"] != "matrix":
        ranks.append([identity(group.baseline)])
    return append(root, "shortlist", key=key, ranks=ranks)


def formal(root, registration, key, group, qualified):
    op = group.op
    device, policy = registration["environment"]["device"], registration["config"]["measurement"]
    first, args = next(iter(group.samples.items()))
    ctx = Context(root, device, {}, None)
    fixed = len(qualified) == 1 and next(iter(qualified.values()))["backend"] == "model"
    timing = dict(samples_ms={})
    if fixed:
        choice = dict(status="fixed_operator", selected=next(iter(qualified)))
    else:
        if qualified:
            ref = Reference(op, args, policy)
            runners = {i: capture(Bound(op, c, ctx), args, ref, policy["warmup"]) for i, c in qualified.items()}
            timing = Timer(device, op["phase"], policy).measure(runners, "formal")
        choice = selection(timing["samples_ms"], policy["tie"])
    return append(root, "formal", key=key, precision=op["precision"], input=first,
                  finalists=qualified, checks=group.numeric, timing=timing, selection=choice)


def replay(root, registration, key, group, formal):
    device, policy = registration["environment"]["device"], registration["config"]["measurement"]
    winner = formal["selection"]["selected"]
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
    return append(root, "replay", key=key, id=winner, numeric=numeric, timing=timing,
                  executable=True, **drift)
