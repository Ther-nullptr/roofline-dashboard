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
                source=entry["implementation"].get("source"), implementation_id=entry["id"],
                performance=entry["performance"])

def compare(native, extended):
    """Read verified dashboard points only after both runs, never in discovery."""
    from ..pipeline import verify
    from ..records import verified_registration
    left, right = map(verified_registration, (native, extended))
    if (left["config"].get("search", "native"), right["config"].get("search")) != ("native", "extended"):
        raise ValueError("expected Native then Extended")
    if left["environment"]["device"] != right["environment"]["device"]:
        raise ValueError("comparison requires the same device")
    if left["assets"] != right["assets"] or any(left["config"].get(k) != right["config"].get(k)
            for k in ("model", "load", "measurement", "workspace_mib", "allow_fp8_fast_accum")):
        raise ValueError("different inputs or measurement contracts")
    reports = [verify(root, points=True) for root in (native, extended)]
    if reports[0]["workload"] != reports[1]["workload"]:
        raise ValueError("different captured contracts, calls or representative inputs")
    result = {}
    for name, report in zip(("native", "extended"), reports):
        result[name] = dict(tools=report["coverage"]["tools"], missing=report["missing"],
                            incomplete=report["incomplete"], errors=report["coverage"]["errors"],
                            strict_missing=report.get("strict", {}).get("missing_by_precision", {}),
                            strict_incomplete=report.get("strict", {}).get("incomplete", []),
                            build=report["coverage"].get("cutlass_build"))
    def points(report):
        strict = report.get("strict", {}).get("dashboard", {})
        for precision, rows in report["dashboard"].items():
            for label, point in rows.items():
                yield (precision, "loose" if precision in strict else "default", label), point
        for precision, rows in strict.items():
            for label, point in rows.items():
                yield (precision, "strict", label), point
    a, b = [dict(points(report)) for report in reports]
    result["points"] = []
    for key in sorted(a.keys() | b.keys()):
        x, y = a.get(key), b.get(key)
        paired = x and y and all(x.get(k) == y.get(k) for k in ("ops", "operand_bytes", "contract_id"))
        result["points"].append(dict(precision=key[0], profile=key[1], point=key[2], native=x, extended=y,
                                     speedup=x["p50_ms"] / y["p50_ms"] if paired else None))
    return result
