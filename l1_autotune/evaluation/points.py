"""Dashboard view, derived after search. No tool calls or extra measurements."""
from statistics import geometric_mean, mean, median

from .. import policy
from .linear_core import traffic
from .numerics import implementation_error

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


def operator_points(state, table):
    """One measured GEMM per captured contract, including independent Head phases."""
    result = {}
    for precision, captured in state["capture"].items():
        result[precision] = points = {}
        for key, group in captured["groups"].items():
            op = group["contract"]
            entry = table["entries"].get(key)
            if op["family"] != "matrix" or not entry:
                continue
            if op.get("calibration"):
                label = f'Square {op["m"]}³'
            else:
                roles = dict.fromkeys(site.rsplit(".", 1)[-1] for site, _ in group["calls"])
                names = [role.removesuffix("_proj").title() if role != "lm_head" else "Head" for role in roles]
                label = op["phase"].title() + " " + "/".join(names)
            if label in points:
                label += " " + key[:8]
            m, n, k = (op[x] for x in ("m", "n", "k"))
            ops, size = 2*m*n*k, traffic(op)
            impl, uid, final = entry["implementation"], entry["id"], state["formal"][key]
            points[label] = dict(contract_id=key, shape=[m, n, k], backend=impl["backend"],
                                 source=impl["source"], implementation_id=uid,
                                 implementation_error=implementation_error(final["checks"][uid]),
                                 samples=len(final["timing"]["samples_ms"][uid]),
                                 p50_ms=entry["p50_ms"], throughput=ops / entry["p50_ms"] / 1e9,
                                 ops=ops, operand_bytes=size, ai=ops / size)
    return result


def dashboard(state, table, *, intervals=None):
    """Combine calibration finals with model intervals, or read an archived replay."""
    result = {}
    for p in state["capture"] if intervals is None else intervals:
        captured = state["capture"][p]
        points = {}
        roles = {}
        for key, group in captured["groups"].items():
            op = group["contract"]
            if op["family"] != "matrix" or key not in table["entries"]:
                continue
            if op.get("calibration"):
                entry = table["entries"][key]
                stage = "replay" if intervals is None else "formal"
                times = state[stage][key]["timing"]["samples_ms"][entry["id"]]
                points[f'Square {op["m"]}³'] = _point(key, op, entry, times)
            else:
                for site, _ in group["calls"]:
                    roles[op["phase"], site.rsplit(".", 1)[-1]] = key

        if intervals is None:
            aggregate = state["aggregate"].get(p, {}).get("steps", [])
            linear = state["linear"].get(p, {}).get("steps", [])
        else:
            aggregate, linear = intervals[p]["steps"], []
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
        if intervals is not None:
            for label, point in points.items():
                point["statistic"] = "final_p50" if label.startswith("Square ") else "replay_p50"
                point["throughput"] = point["ops"] / point["p50_ms"] / 1e9
        result[p] = points
    return result


def _point(key, op, entry, times):
    shape = [op[a] for a in ("m", "n", "k")]
    return dict(stats(2 * shape[0] * shape[1] * shape[2], traffic(op), times),
                contract_id=key, shape=shape, backend=entry["implementation"]["backend"],
                source=entry["implementation"].get("source"), implementation_id=entry["id"],
                performance=entry.get("performance"))


def _base_tools(registration):
    """Compare the installed tools and shared policy, excluding search-space extensions."""
    env = registration["environment"]
    keys = ("version", "headers", "nvmmh_version", "library_sha256",
            "profiler_sha256", "upstream_sha256")
    capabilities = ("families", "matrix_precisions", "gemm_flags", "block_scaled_gemm_flags")
    versions = {}
    for name, tool in env.get("tools", {}).items():
        installed = tool.get("installed", tool.get("available"))
        # A build-only supplement may add precisions without changing the base installation.
        supported = {k: sorted(tool[k]) for k in capabilities if installed and k in tool}
        versions[name] = (installed, *(tool.get(k) for k in keys), supported)
    extensions = {*policy.EXTENSIONS, "build_supplement", "build_jobs", "stream_k_splits",
                  "bf16_split_k", "integer_split_k", "fp8_split_k"}
    settings = {}
    cfg = registration.get("guided", {}).get("ceiling", registration["config"])
    for name, options in cfg.get("tools", {}).items():
        for precision, phase, effective in policy.variants(options):
            effective.setdefault("fast_accum", "both")
            settings[name, precision, phase] = {k: v for k, v in effective.items() if k not in extensions}
    return env.get("nvcc"), versions, settings


def _search_cost(root):
    """Count worker time including retries. The review pause is outside the workers."""
    from ..records import rows
    stages, ready, wait = {}, None, 0.
    for row in rows(root):
        if row["event"] == "stage_time":
            stage = row["stage"]
            stages[stage] = stages.get(stage, 0.) + row["seconds"]
        elif row["event"] == "review_ready":
            ready = row["time_ns"]
        elif row["event"] == "review_decision" and ready is not None:
            wait = (row["time_ns"] - ready) / 1e9
    return dict(stage_seconds=stages, search_seconds=sum(stages.values()), review_wait_seconds=wait)


def compare(native, guided):
    """Compare matched single-operator finals after both runs have finished."""
    from ..pipeline import verify
    from ..records import verified_registration
    left, right = map(verified_registration, (native, guided))
    names = ("native", "guided_extended")
    modes = left["config"].get("search", "native"), right["config"].get("search")
    if modes != names or "guided" in left or "guided" not in right:
        raise ValueError("expected Native then Agent-guided Extended")
    if left["code"] != right["code"]:
        raise ValueError("different tuning code")
    if (left.get("schema", 1) >= 15) != (right.get("schema", 1) >= 15):
        raise ValueError("different timing protocols")
    if left["environment"]["device"] != right["environment"]["device"]:
        raise ValueError("comparison requires the same device")
    if _base_tools(left) != _base_tools(right):
        raise ValueError("different base tools or search policies")
    if left["assets"] != right["assets"] or any(left["config"].get(k) != right["config"].get(k)
            for k in ("model", "load", "measurement", "budget", "workspace_mib", "allow_fp8_fast_accum")):
        raise ValueError("different inputs, budgets or measurement contracts")
    reports = [verify(root, points=True) for root in (native, guided)]
    if reports[0]["workload"] != reports[1]["workload"]:
        raise ValueError("different captured contracts, calls or representative inputs")
    result = {}
    if "accuracy" in reports[0]:
        result["accuracy"] = reports[0]["accuracy"]
    for name, root, report in zip(names, (native, guided), reports):
        result[name] = dict(tools=report["coverage"]["tools"], missing=report["missing"],
                            incomplete=report["incomplete"], errors=report["coverage"]["errors"],
                            strict_missing=report.get("strict", {}).get("missing_by_precision", {}),
                            strict_incomplete=report.get("strict", {}).get("incomplete", []),
                            build=report["coverage"].get("cutlass_build"))
        result[name].update(_search_cost(root))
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
        result["points"].append(dict(zip(names, (x, y)), precision=key[0], profile=key[1], point=key[2],
                                     speedup=x["p50_ms"] / y["p50_ms"] if paired else None))
    result["summary"] = {}
    for profile in sorted({p["profile"] for p in result["points"]}):
        rows = [p for p in result["points"] if p["profile"] == profile]
        ratios = [p["speedup"] for p in rows if p["speedup"] is not None]
        result["summary"][profile] = dict(
            paired=len(ratios), total=len(rows),
            throughput_change_pct=100 * (geometric_mean(ratios) - 1) if ratios else None)
    return result
