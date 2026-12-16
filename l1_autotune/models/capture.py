"""Capture the actual calls and keep just one example per role and decode position."""
import gc
import hashlib

from . import llama, original
from ..backends import Context
from ..contracts import digest
from ..evaluation.numerics import Reference
from ..records import append
from ..runtime import Bound, freeze


def fingerprint(tensor):
    import torch
    raw = tensor.detach().contiguous().view(torch.uint8).cpu()
    return hashlib.sha256(raw.numpy()).hexdigest()


class Group:
    def __init__(self, op, base, ctx, finalists):
        self.op, self.baseline = op, base
        self.samples, self.calls = {}, []
        self.control = Bound(op, base, ctx)
        self.finalists, self.error = {}, None
        self.verified = 0
        if finalists:
            try:
                self.finalists = {i: Bound(op, x, ctx) for i, x in finalists.items() if x != base}
            except Exception as e:
                self.error = f"finalist load: {e}"

    def apply(self, args, site, step, policy, verify):
        role = site.rsplit(".", 1)[-1]
        self.calls.append([site, step])
        self.samples.setdefault(f"{role}/{step}", args)
        result = self.control(*args)
        if verify and self.error is None:
            # On replay, independently check finalists on every layer, including
            # calls whose inputs are released immediately after this projection.
            try:
                ref = Reference(self.op, args, policy)
                ref.output(result)
                for binding in self.finalists.values():
                    ref.check(binding, args)
                self.verified += 1
            except Exception as e:
                self.error = f"{site}/{step}: {e}"
        return result

    def describe(self):
        return dict(contract=self.op, baseline=self.baseline, calls=self.calls,
                    inputs={label: [fingerprint(t) for t in args] for label, args in self.samples.items()})


def select(groups, limit, families):
    if families:
        groups = {k: g for k, g in groups.items() if g.op["family"] in families}
    if not limit:
        return groups
    counts, selected = {}, {}
    for key, group in groups.items():
        pair = (group.op["phase"], group.op["family"])
        if counts.get(pair, 0) < limit:
            selected[key] = group
            counts[pair] = counts.get(pair, 0) + 1
    return selected


def capture(root, registration, p, existing, replay):
    cfg = registration["config"]
    groups = {}

    def execute(op, args, site, step):
        key = digest(op)
        if key not in groups:
            def record(event, **details):
                append(root, event, key=key, backend="model", **details)
            ctx = Context(root, registration["environment"]["device"],
                          dict(timeout_s=cfg["budget"]["tool_timeout_s"]), record)
            if existing is None:
                if replay is not None:
                    raise ValueError("no frozen model binding for replay")
                base = freeze(original.prepare(op, args, ctx), root)
            else:
                base = existing["models"][key]
            finalists = replay.get(key, {}).get("finalists") if replay is not None else None
            groups[key] = Group(op, base, ctx, finalists)
        return groups[key].apply(args, site, step, cfg["measurement"], replay is not None and key in replay)

    request = llama.collect(cfg, p, execute)
    gc.collect()
    models = {key: group.baseline for key, group in groups.items()}
    observed = len(groups)
    groups = select(groups, cfg["limit_per_family_phase"], cfg.get("families"))
    request.update(observed_contracts=observed, selected_contracts=len(groups))
    evidence = {key: group.describe() for key, group in groups.items()}
    if existing is None:
        append(root, "capture", key=p, request=request, models=models, groups=evidence)
    elif existing["request"] != request or existing["groups"] != evidence:
        raise ValueError("recollected calls, tokens, contracts or operands differ")
    return groups
