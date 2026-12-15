"""Paired CUDA Graph measurements, following the original L1 comparison protocol."""
import math
import random
import time
from decimal import Decimal
from itertools import combinations
from statistics import median


SEEDS = {"screen": 11, "formal": 23, "replay": 47}


def capture(binding, args, reference, warmup, *, pool=None):
    import torch
    for _ in range(warmup):
        binding.run(args)
    graph = torch.cuda.CUDAGraph()
    graph.capture_begin(pool=pool)
    try:
        out = binding.run(args)
    finally:
        graph.capture_end()
    graph.replay()
    reference.output(out)
    # Keep every referenced allocation and loaded module alive with the graph.
    def replay():
        graph.replay()
    replay.resources = (binding, args, out)
    return replay


def orders(size, rounds, seed):
    rng = random.Random(seed)
    order, shifts = list(range(size)), list(range(size))
    for turn in range(rounds):
        if turn % size == 0:
            rng.shuffle(order)
            rng.shuffle(shifts)
        offset = shifts[turn % size]
        yield order[offset:] + order[:offset]


class Timer:
    def __init__(self, device, phase, anchor, policy):
        import torch
        self.anchor, self.policy = anchor, policy
        self.begin, self.end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        self.evict = None
        if phase == "decode":
            self.evict = torch.zeros(2 * device["l2"], dtype=torch.uint8, device="cuda")

    def sample(self, run):
        if self.evict is None:
            self.anchor()
        else:
            self.evict.add_(1)
        self.begin.record()
        run()
        self.end.record()
        self.end.synchronize()
        ms = self.begin.elapsed_time(self.end)
        if not 0 < ms < math.inf:
            raise ValueError("invalid CUDA event duration")
        return ms

    def measure(self, runners, stage):
        ids = sorted(runners)
        seed = SEEDS[stage]
        if stage != "screen":
            # Stabilize clocks with the same workload before both long comparisons.
            deadline = time.monotonic() + self.policy["settle_ms"] / 1000
            while time.monotonic() < deadline:
                self.sample(self.anchor)
        probes = self.policy["warmup"] if stage == "screen" else self.policy["formal"]
        before = [self.sample(self.anchor) for _ in range(probes)]
        series = {key: [] for key in ids}
        for order in orders(len(ids), self.policy[stage], seed):
            for i in order:
                series[ids[i]].append(self.sample(runners[ids[i]]))
        after = [self.sample(self.anchor) for _ in range(probes)]
        return dict(samples_ms=series, before=before, after=after, seed=seed,
                    mode="warm_anchor" if self.evict is None else "l2_sweep")


def _valid_series(values, count):
    return (isinstance(values, list) and len(values) == count
            and all(type(x) in (int, float) and 0 < x < math.inf for x in values))


def check_measurement(timing, ids, stage, phase, policy):
    """Validate both participants and anchor probes against Timer.measure."""
    mode = "l2_sweep" if phase == "decode" else "warm_anchor"
    probes = policy["warmup"] if stage == "screen" else policy["formal"]
    series = timing.get("samples_ms") if isinstance(timing, dict) else None
    if (not isinstance(series, dict) or series.keys() != ids
            or timing.get("mode") != mode or timing.get("seed") != SEEDS[stage]
            or not all(_valid_series(v, policy[stage]) for v in series.values())
            or not all(_valid_series(timing.get(k), probes) for k in ("before", "after"))):
        raise ValueError(f"invalid {stage} timing evidence")


def _percentile(values, q):
    ordered = sorted(values)
    i = (len(ordered) - 1) * q
    return ordered[int(i)] + (i - int(i)) * (ordered[math.ceil(i)] - ordered[int(i)])


def relation(left, right, tie, *, legacy=False):
    tail = 0.1
    if not legacy:
        # Compare the recorded decimals at the boundary: (10 - 9.9) / 10 is
        # exactly 1%, but the binary float subtraction puts it just below 1%.
        left, right = ([Decimal(str(x)) for x in series] for series in (left, right))
        tail, tie = Decimal("0.1"), Decimal(str(tie))
    saved = [b-a for a, b in zip(left, right)]
    # Savings are a fraction of the slower time in each paired round.
    # Only archived comparisons used the right-hand operand as denominator.
    relative = median(d / (b if legacy else max(a, b)) for d, a, b in zip(saved, left, right))
    lo, hi = _percentile(saved, tail), _percentile(saved, 1 - tail)
    if lo <= 0 <= hi or abs(relative) < tie:
        return 0
    return 1 if lo > 0 else -1


def decide(formal, replay, baseline, policy, *, legacy=False):
    banks = formal["samples_ms"], replay["samples_ms"]
    a, b = banks
    if a.keys() != b.keys() or baseline not in a or formal["mode"] != replay["mode"]:
        raise ValueError("formal/replay field mismatch")
    for stage, timing in (("formal", formal), ("replay", replay)):
        for samples in timing["samples_ms"].values():
            if not _valid_series(samples, policy[stage]):
                raise ValueError("invalid paired series")
        drift = abs(median(timing["after"]) / median(timing["before"]) - 1)
        if drift > policy["drift"]:
            return dict(status="anchor_drift", selected=None, stage=stage, drift=drift)

    def comparisons(bank):
        scores = {(i, i): 0 for i in bank}
        for i, j in combinations(sorted(bank), 2):
            score = relation(bank[i], bank[j], policy["tie"], legacy=legacy)
            scores[i, j] = score
            scores[j, i] = relation(bank[j], bank[i], policy["tie"], legacy=True) if legacy else -score
        return scores

    first, second = map(comparisons, banks)
    left, right = ({i for i in a if all(scores[i, j] >= 0 for j in a)} for scores in (first, second))
    if any(first[i, j] * second[i, j] < 0 for i in left | right for j in a):
        return dict(status="ranking_reversal", selected=None)
    common = left & right
    if baseline in common:
        return dict(status="retained" if len(a) > 1 else "baseline_only", selected=baseline)
    better = [i for i in sorted(common) if first[i, baseline] > 0 and second[i, baseline] > 0]
    return (dict(status="improved", selected=better[0]) if better
            else dict(status="no_common_winner", selected=None))
