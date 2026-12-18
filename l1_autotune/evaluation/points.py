"""Dashboard view, derived after search. No tool calls or extra measurements."""
from statistics import mean, median

from .linear_core import traffic

ROLES = (("prefill", "q_proj"), ("prefill", "o_proj"), ("prefill", "gate_proj"),
         ("prefill", "down_proj"), ("decode", "q_proj"))


def stats(ops, size, times):
    rates = [ops / t / 1e9 for t in times]
    return dict(samples=len(times), p50_ms=median(times), mean=mean(rates), maximum=max(rates),
                ops=ops, operand_bytes=size, ai=ops / size)


def _phase(rows, phase):
    return [row for row in rows if (row["step"] == 0) == (phase == "prefill")]


def _per_token(rows):
    return [mean(times) for times in zip(*(row["samples_ms"] for row in rows))]


def dashboard(state, table):
    """Squares use B1 replay. Model points use the raw intervals in B2."""
    result = {}
    for p, captured in state["capture"].items():
        points = {}
        roles = {}
        for key, group in captured["groups"].items():
            op = group["contract"]
            if op["family"] != "matrix" or key not in table["entries"]:
                continue
            if op.get("calibration"):
                entry = table["entries"][key]
                times = state["replay"][key]["timing"]["samples_ms"][entry["id"]]
                points[f'Square {op["m"]}³'] = _point(key, op, entry, times)
            else:
                for site, _ in group["calls"]:
                    roles[op["phase"], site.rsplit(".", 1)[-1]] = key

        aggregate = state["aggregate"].get(p, {}).get("steps", [])
        linear = state["linear"].get(p, {}).get("steps", [])
        for phase, role in ROLES:
            key = roles.get((phase, role))
            times = [t for row in _phase(aggregate, phase) for t in row["roles"].get(role, [])]
            if not key or not times:
                continue
            entry = table["entries"][key]
            label = phase.title() + "-" + role.split("_")[0].title()
            points[label] = _point(key, entry["contract"], entry, times)

        for phase in ("prefill", "decode"):
            data = _phase(aggregate, phase)
            if not data:
                continue
            row = data[0]
            summary = stats(row["ops"], row["operand_bytes"], _per_token(data))
            summary.update(calls=row["calls"], backends=row["backends"])
            full = _phase(linear, phase)
            if full:
                summary["unfused_p50_ms"] = median(_per_token(full))
            points[phase.title() + " Linear Core"] = summary
        result[p] = points
    return result


def _point(key, op, entry, times):
    shape = [op[a] for a in ("m", "n", "k")]
    return dict(stats(2 * shape[0] * shape[1] * shape[2], traffic(op), times),
                contract_id=key, shape=shape, backend=entry["implementation"]["backend"],
                performance=entry["performance"])
