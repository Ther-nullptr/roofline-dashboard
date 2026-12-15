"""Compare only implementations actually exported by a tool, plus the model."""
from statistics import median

from ..backends import Context
from ..contracts import digest
from ..discovery import discover
from ..records import append
from ..runtime import Bound, identity
from .numerics import Reference
from .timing import Timer, capture, decide


def compete(root, registration, saved, key, group, captured):
    import torch
    cfg, device = registration["config"], registration["environment"]["device"]
    policy = cfg["measurement"]
    op = group.op
    refs = {tag: Reference(op, args, policy) for tag, args in group.samples.items()}
    first, args = next(iter(group.samples.items()))
    ctx = Context(root, device, {}, None)

    def check(binding):
        return {tag: refs[tag].check(binding, inputs) for tag, inputs in group.samples.items()}

    def graph(binding):
        return capture(binding, args, refs[first], policy["warmup"])

    base = identity(group.baseline)
    base_checks = check(group.control)
    anchor = graph(group.control)
    timer = Timer(device, op["phase"], anchor, policy)
    finalists = {base: group.baseline}
    screen_sha256 = {}
    seen = {base}
    for name in cfg["tools"]:
        try:
            batch = discover(root, op, args, name, registration, saved)
        except Exception as e:
            append(root, "tool_error", key=key, backend=name, reason=f"{type(e).__name__}: {e}"[:1000])
            continue
        append(root, "participation", key=key, backend=name, discovery=batch["key"],
               status=batch["status"], offered=len(batch["implementations"]))
        valid = []
        for data in batch["implementations"]:
            candidate = identity(data)
            info = dict(key=key, backend=name, source=data["source"], id=candidate)
            if candidate in seen:
                append(root, "duplicate", **info)
                continue
            seen.add(candidate)
            try:
                binding = Bound(op, data, ctx)
                checked = check(binding)
                trial = timer.measure({base: anchor, candidate: graph(binding)}, "screen")
                screen = append(root, "screen", **info, input=first, numeric=checked, timing=trial)
                valid.append((median(trial["samples_ms"][candidate]), candidate, data, digest(screen)))
            except Exception as e:
                append(root, "rejected", **info, reason=f"{type(e).__name__}: {e}"[:1000])
            finally:
                # Release the expired graph's private pool outside timed work.
                torch.cuda.empty_cache()
        for _, candidate, data, receipt in sorted(valid)[:policy["per_tool"]]:
            finalists[candidate] = data
            screen_sha256[candidate] = receipt

    runners = {base: anchor}
    for candidate, data in finalists.items():
        if candidate != base:
            runners[candidate] = graph(Bound(op, data, ctx))
    append(root, "formal", key=key, precision=op["precision"], input=first, baseline=base,
           capture_sha256=digest(captured), screen_sha256=screen_sha256,
           numeric=base_checks, finalists=finalists, timing=timer.measure(runners, "formal"))


def replay(root, registration, key, group, formal):
    policy = registration["config"]["measurement"]
    if group.error or group.verified != len(group.calls):
        raise ValueError(group.error or "not all real inputs passed")
    base = identity(group.baseline)
    if formal["baseline"] != base or formal["finalists"][base] != group.baseline:
        raise ValueError("model baseline changed")
    args = group.samples[formal["input"]]
    ref = Reference(group.op, args, policy)
    bindings = {base: group.control, **group.finalists}
    if set(bindings) != set(formal["finalists"]):
        raise ValueError("missing frozen finalist")
    runners = {i: capture(binding, args, ref, policy["warmup"]) for i, binding in bindings.items()}
    timer = Timer(registration["environment"]["device"], group.op["phase"], runners[base], policy)
    trial = timer.measure(runners, "replay")
    choice = decide(formal["timing"], trial, base, policy)
    append(root, "replay", key=key, verified=group.verified, timing=trial, decision=choice,
           formal_sha256=digest(formal))
