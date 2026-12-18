"""Fill final comparison slots with implementations checked on every real call."""
from collections import Counter, deque
from time import monotonic

from ..backends import Context
from ..discovery import remaining_budget
from ..models.capture import capture
from ..records import append
from ..runtime import Bound, identity
from .numerics import passes, strict_policy


class Qualifier:
    """One cursor per tool and contract. Share execution when both target the same ID."""
    def __init__(self, key, op, ctx, ranks, exports, policy):
        self.key, self.op, self.ctx, self.exports = key, op, ctx, exports
        self.checked, self.active = {}, {}
        self.deadline = float("inf")
        self.queues = {"loose": [deque(rank) for rank in ranks]}
        self.exact = op["family"] == "matrix" and op["precision"].startswith("INT")
        if op["family"] == "matrix" and not self.exact:
            self.strict = strict_policy(policy, op["precision"])
            self.queues["strict"] = [deque(rank) for rank in ranks]
        self.failed = set()
        self.tested = set()

    def nominees(self):
        picks = {mode: [q[0] for q in queues if q] for mode, queues in self.queues.items()}
        if self.exact:
            picks["strict"] = picks["loose"]
        return picks

    def check(self, reference, args, site, step):
        current = {}
        for mode, queues in self.queues.items():
            for queue in queues:
                while queue:
                    uid = queue[0]
                    if uid in self.failed:
                        queue.popleft()
                        continue
                    if uid not in current:
                        if uid not in self.active and monotonic() >= self.deadline:
                            append(self.ctx.root, "budget_exhausted", key=self.key,
                                   backend=self.exports[uid]["backend"], profile=mode)
                            queue.clear()
                            break
                        self.tested.add(uid)
                        try:
                            if uid not in self.active:
                                self.active[uid] = Bound(self.op, self.exports[uid], self.ctx)
                            current[uid] = reference.check(self.active[uid], args)
                        except Exception as exc:
                            self.failed.add(uid)
                            self.active.pop(uid, None)
                            append(self.ctx.root, "qualification_rejected", key=self.key,
                                   backend=self.exports[uid]["backend"], id=uid, site=site, step=step,
                                   numeric=getattr(exc, "evidence", None), reason=f"{type(exc).__name__}: {exc}"[:1000])
                            continue
                    if mode == "strict" and not passes(current[uid], self.strict):
                        queue.popleft()
                        if uid not in self.nominees()["loose"]:
                            self.active.pop(uid, None)
                        continue
                    break
        keep = {uid for ids in self.nominees().values() for uid in ids}
        for uid in list(self.checked):
            if uid not in keep:
                del self.checked[uid]
        for uid in keep:
            self.checked.setdefault(uid, []).append(current[uid])


def contract_exports(group, shortlist, discovery):
    # The same Lt token may be recommended for one shape and enumerated for another.
    exports = {identity(c): c for key in shortlist["discoveries"] for c in discovery[key]["implementations"]}
    if group["contract"]["family"] != "matrix":
        exports[identity(group["baseline"])] = group["baseline"]
    return exports


def qualify(root, registration, state, precision, session=None):
    original = state["capture"][precision]
    ctx = Context(root, registration["environment"]["device"], {}, None)
    policy = registration["config"]["measurement"]
    remaining = remaining_budget(registration, state["discovery"])
    pending = {}
    for k, group in original["groups"].items():
        if k in state["shortlist"] and k not in state["formal"]:
            shortlist = state["shortlist"][k]
            exports = contract_exports(group, shortlist, state["discovery"])
            pending[k] = Qualifier(k, group["contract"], ctx, shortlist["ranks"], exports, policy)
    session = {} if session is None else session
    while pending:
        start = monotonic()
        for q in pending.values():
            q.checked.clear()
            q.deadline = start + remaining
        groups = capture(root, registration, precision, original, pending, session=session)
        elapsed = monotonic() - start
        remaining -= elapsed
        append(root, "qualification_pass", precision=precision, seconds=elapsed)
        for k, q in list(pending.items()):
            group = groups[k]
            if all(len(items) == len(group.calls) for items in q.checked.values()):
                group.numeric.update(q.checked)
                group.nominees = q.nominees()
                group.tested = dict(Counter(q.exports[i]["backend"] for i in q.tested))
                group.qualify = None
                del pending[k]
                q.active.clear()
                yield k, group, {i: q.exports[i] for i in q.checked}
        del groups
