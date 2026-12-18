"""Capture once per physical contract. Retain one sample per role and step for replay and validation."""
import hashlib

from . import llama, original, quantization
from ..backends import Context
from ..contracts import contract, digest, workspace_bytes
from ..evaluation.numerics import Reference, sample_seed
from ..records import append
from ..runtime import Bound, freeze


def fingerprint(tensor):
    import torch
    raw = tensor.detach().contiguous().view(torch.uint8).cpu()
    return hashlib.sha256(raw.numpy()).hexdigest()


class Group:
    def __init__(self, op, base, ctx, qualify=None):
        self.op, self.baseline, self.qualify = op, base, qualify
        self.control = Bound(op, base, ctx) if base else None
        self.samples, self.calls = {}, []
        self.numeric = {}

    def apply(self, args, site, step, policy):
        self.calls.append([site, step])
        tag = f"{site.rsplit('.', 1)[-1]}/{step}"
        first = tag not in self.samples
        self.samples.setdefault(tag, args)
        if self.qualify:
            ref = Reference(self.op, args, policy, seed=sample_seed("qualification", site, step))
            # Keep the original FP8 representative checks, including the second
            # decode step, on the same output as the per-call check.
            if first and self.op["precision"] == "FP8" and self.op["family"] == "matrix":
                ref.representative = Reference(self.op, args, policy)
            self.qualify.check(ref, args, site, step)
        if self.control:
            return self.control(*args)

    def describe(self):
        first, args = next(iter(self.samples.items()))
        return dict(contract=self.op, baseline=self.baseline, calls=self.calls,
                    representatives=list(self.samples), inputs={first: [fingerprint(t) for t in args]})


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


def _squares(cfg, device, precision, execute):
    """Separate seeded calibration workload. Never a substitute for model calls."""
    import torch
    for n in cfg.get("calibration_sizes", []):
        rng = torch.Generator(device="cuda").manual_seed(n)

        def packed():
            x = torch.randn(n, n, device="cuda", dtype=torch.bfloat16, generator=rng)
            return quantization.weights(precision, x)

        args = quantization.matrix_args(packed(), packed())
        op = contract(precision, "prefill", "matrix", n, n, n, args, workspace_bytes(cfg, device["memory"]),
                      allow_fp8_fast_accum=cfg["allow_fp8_fast_accum"])
        op["calibration"] = "square"
        execute(op, args, f"square.{n}", 0)


def capture(root, registration, p, existing=None, qualifiers=None, *, session=None):
    cfg, device = registration["config"], registration["environment"]["device"]
    groups = {}

    def execute(op, args, site, step):
        key = digest(op)
        if key not in groups:
            def record(event, **details):
                append(root, event, key=key, backend="model", **details)
            ctx = Context(root, device, dict(timeout_s=cfg["budget"]["tool_timeout_s"]), record)
            # Calibration has no downstream model input to produce.
            base = None
            if not op.get("calibration"):
                base = existing["models"][key] if existing else freeze(original.prepare(op, args, ctx), root)
            groups[key] = Group(op, base, ctx, (qualifiers or {}).get(key))
        return groups[key].apply(args, site, step, cfg["measurement"])

    request = llama.collect(cfg, p, execute, session=session)
    _squares(cfg, device, p, execute)
    models = {key: group.baseline for key, group in groups.items()}
    observed = len(groups)
    groups = select(groups, cfg["limit_per_family_phase"], cfg.get("families"))
    request.update(observed_contracts=observed, selected_contracts=len(groups),
                   calibration_contracts=len(cfg.get("calibration_sizes", [])))
    if qualifiers is not None:
        return groups
    evidence = {key: group.describe() for key, group in groups.items()}
    if existing is None:
        append(root, "capture", key=p, request=request, models=models, groups=evidence)
    elif existing["request"] != request or existing["groups"] != evidence:
        raise ValueError("recollected calls, tokens, contracts or canonical operands differ")
    return groups
