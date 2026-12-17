"""Capture the actual calls and keep just one example per role and decode position."""
import gc
import hashlib
from collections import defaultdict

from . import llama, original
from ..backends import Context
from ..contracts import binding_key, role_for, digest
from ..evaluation.numerics import Reference, sample_seed
from ..records import append
from ..runtime import Bound, freeze, identity


def fingerprint(tensor):
    import torch
    raw = tensor.detach().contiguous().view(torch.uint8).cpu()
    return hashlib.sha256(raw.numpy()).hexdigest()


class Group:
    def __init__(self, op, base, ctx, finalists, role=None, qualify=None):
        self.role, self.qualify = role, qualify
        self.failed = {}
        self.numeric = defaultdict(list)
        self.base_id = identity(base)
        self.op, self.baseline = op, base
        self.samples, self.calls = {}, []
        self.control = Bound(op, base, ctx)
        self.finalists, self.error = {}, None
        self.verified = 0
        for i, data in (finalists or {}).items():
            if data != base:
                try:
                    self.finalists[i] = Bound(op, data, ctx)
                except Exception as e:
                    self.failed[i] = f"finalist load: {e}"

    def apply(self, args, site, step, policy, verify):
        role = site.rsplit(".", 1)[-1]
        self.calls.append([site, step])
        self.samples.setdefault(f"{role}/{step}", args)
        result = self.control(*args)
        if (verify or self.qualify) and self.error is None:
            try:
                stage = "qualification" if self.qualify else "replay"
                boundaries = []
                if verify and self.op["family"] == "matrix":
                    for binding in self.finalists.values():
                        if binding.tile:
                            boundaries.append(binding.tile[:2])
                        if binding.staged and binding.native["slabs"] > 1:
                            boundaries.append([binding.native["m"], None])
                ref = Reference(self.op, args, policy, seed=sample_seed(stage, site, step),
                                boundaries=boundaries)
                self.numeric[self.base_id].append(ref.output(result))
                if self.qualify:
                    self.qualify.check(ref, args, site, step)
                for i, binding in list(self.finalists.items()):
                    try:
                        self.numeric[i].append(ref.check(binding, args))
                    except Exception as e:
                        self.failed[i] = dict(site=site, step=step, reason=str(e), numeric=getattr(e, "evidence", None))
                        del self.finalists[i]
                self.verified += 1
            except Exception as e:
                self.error = f"{site}/{step}: {e}"
        return result

    def describe(self):
        return dict(**({"role": self.role} if self.role else {}), contract=self.op, baseline=self.baseline, calls=self.calls,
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


def capture(root, registration, p, existing, replay, qualifiers=None, *, session=None):
    cfg = registration["config"]
    groups, controls = {}, {}

    def execute(op, args, site, step):
        role = role_for(op, site) if registration.get("schema", 1) >= 5 else None
        key = binding_key(op, role)
        if key not in groups:
            def record(event, **details):
                append(root, event, key=key, backend="model", **details)
            ctx = Context(root, registration["environment"]["device"],
                          dict(timeout_s=cfg["budget"]["tool_timeout_s"]), record)
            if existing is None:
                if replay is not None:
                    raise ValueError("no frozen model binding for replay")
                physical = digest(op)
                if physical not in controls:
                    controls[physical] = freeze(original.prepare(op, args, ctx), root)
                base = controls[physical]
            else:
                base = existing["models"][key]
            finalists = None
            if replay is not None and key in replay:
                row = replay[key]
                winner = row["selection"]["selected"]
                finalists = {winner: row["finalists"][winner]}
            groups[key] = Group(op, base, ctx, finalists, role, (qualifiers or {}).get(key))
        return groups[key].apply(args, site, step, cfg["measurement"], replay is not None and key in replay)

    request = llama.collect(cfg, p, execute, session=session)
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
