"""Fill final comparison slots with implementations checked on every real call."""
from collections import deque

from ..backends import Context
from ..models.capture import capture
from ..records import append
from ..runtime import Bound, identity
from .contest import screen
from .timing import Timer, capture as graph
from .numerics import Reference
from ..contracts import digest


class Qualifier:
    def __init__(self, key, op, ctx, ranks, exports, count):
        self.key, self.op, self.ctx = key, op, ctx
        self.queues = [deque(rank) for rank in ranks]
        self.active = [{} for _ in ranks]
        self.exports, self.count = exports, count
        self.checked = {}

    def check(self, reference, args, site, step):
        for pending, active in zip(self.queues, self.active):
            # Try replacements on the failing input immediately. A replacement
            # that missed earlier calls must still pass a complete forward.
            for i in list(active):
                self._try(i, active, reference, args, site, step)
            while len(active) < self.count and pending:
                self._try(pending.popleft(), active, reference, args, site, step)

    def screen_replacements(self, group, receipts, policy):
        # A deferred implementation can only reach formal comparison after both
        # complete layer qualification and the same paired screen as its peers.
        extra = self.checked.keys() - receipts.keys()
        if not extra:
            return True
        first, args = next(iter(group.samples.items()))
        refs = {tag: Reference(self.op, inputs, policy) for tag, inputs in group.samples.items()}
        anchor = graph(group.control, args, refs[first], policy["warmup"])
        timer = Timer(self.ctx.device, self.op["phase"], anchor, policy)
        for active in self.active:
            for i in extra.intersection(active):
                try:
                    receipts[i] = digest(screen(self.ctx.root, self.key, self.exports[i],
                                                active[i], group, timer, refs))
                except Exception as exc:
                    del active[i], self.checked[i]
                    append(self.ctx.root, "rejected", key=self.key, id=i, backend=self.exports[i]["backend"],
                           stage="replacement", reason=str(exc)[:1000], numeric=getattr(exc, "evidence", None))
        return extra <= receipts.keys()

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


def qualify(root, registration, state, precision):
    original = state["capture"][precision]
    exports = {identity(c): c for batch in state["discovery"].values() for c in batch["implementations"]}
    ctx = Context(root, registration["environment"]["device"], {}, None)
    count = registration["config"]["measurement"]["per_tool"]
    pending = {k: Qualifier(k, g["contract"], ctx, state["shortlist"][k]["ranks"], exports, count)
               for k, g in original["groups"].items() if k in state["shortlist"] and k not in state["formal"]}
    session = {}
    while pending:
        for q in pending.values():
            q.checked.clear()
        groups = capture(root, registration, precision, original, None, pending, session=session)
        for k, q in list(pending.items()):
            group = groups[k]
            if group.error or all(len(items) == len(group.calls) for items in q.checked.values()):
                receipts = state["shortlist"][k].get("screen_sha256")
                if not group.error and receipts is not None and not q.screen_replacements(
                        group, receipts, registration["config"]["measurement"]):
                    continue
                group.numeric.update(q.checked)
                group.qualify = None
                del pending[k]
                q.active.clear()
                yield k, group, {i: exports[i] for i in q.checked}
        del groups
