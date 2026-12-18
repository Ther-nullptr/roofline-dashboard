"""Fill final comparison slots with implementations checked on every real call."""
from collections import deque
from time import monotonic

from ..backends import Context
from ..discovery import remaining_budget
from ..models.capture import capture
from ..records import append
from ..runtime import Bound, identity


class Qualifier:
    def __init__(self, key, op, ctx, ranks, exports, count, deadline=float("inf")):
        self.key, self.op, self.ctx = key, op, ctx
        self.exports, self.count, self.deadline = exports, count, deadline
        self.checked, self.active, self.queues = {}, [], []
        for rank in ranks:
            modes = {}
            for i in rank:
                fast = exports[i]["config"].get("fast_accum", False)
                modes.setdefault(fast, deque()).append(i)
            self.queues.append(modes)
            self.active.append({})

    def check(self, reference, args, site, step):
        for queues, active in zip(self.queues, self.active):
            for i in list(active):
                self._try(i, active, reference, args, site, step)
            # Fill the less represented accumulation mode first. After one
            # queue runs out the other may take both slots.
            while queues and len(active) < self.count:
                used = [self.exports[i]["config"].get("fast_accum", False) for i in active]
                mode = min(queues, key=used.count)
                i = queues[mode].popleft()
                if monotonic() >= self.deadline:
                    append(self.ctx.root, "budget_exhausted", key=self.key, backend=self.exports[i]["backend"])
                    queues.clear()
                    break
                if not queues[mode]:
                    del queues[mode]
                self._try(i, active, reference, args, site, step)

    def _try(self, i, active, reference, args, site, step):
        data = self.exports[i]
        try:
            if i not in active:
                active[i] = Bound(self.op, data, self.ctx)
            result = reference.check(active[i], args)
            self.checked.setdefault(i, []).append(result)
        except Exception as exc:
            active.pop(i, None)
            self.checked.pop(i, None)
            append(self.ctx.root, "qualification_rejected", key=self.key, backend=data["backend"],
                   id=i, site=site, step=step, numeric=getattr(exc, "evidence", None),
                   reason=f"{type(exc).__name__}: {exc}"[:1000])


def qualify(root, registration, state, precision, session=None):
    original = state["capture"][precision]
    exports = {identity(c): c for batch in state["discovery"].values() for c in batch["implementations"]}
    ctx = Context(root, registration["environment"]["device"], {}, None)
    count = registration["config"]["measurement"]["per_tool"]
    remaining = remaining_budget(registration, state["discovery"])
    exports.update({identity(g["baseline"]): g["baseline"] for g in original["groups"].values()
                    if g["contract"]["family"] != "matrix"})
    pending = {k: Qualifier(k, g["contract"], ctx, state["shortlist"][k]["ranks"], exports, count)
               for k, g in original["groups"].items() if k in state["shortlist"] and k not in state["formal"]}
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
                group.qualify = None
                del pending[k]
                q.active.clear()
                yield k, group, {i: exports[i] for i in q.checked}
        del groups
