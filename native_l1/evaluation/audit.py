"""Offline views of the same recorded calls, from input inspection to publication."""
from collections import Counter, defaultdict
import re

from .. import policy
from ..backends import Unsupported
from ..contracts import digest, file_hash, physical
from ..discovery import discovery_key
from ..records import rows
from ..runtime import identity
from .numerics import check_evidence
from .timing import check_measurement


def _groups(state):
    for precision, capture in state["capture"].items():
        for key, group in capture["groups"].items():
            op = group["contract"]
            if key != digest(op) or precision != op["precision"]:
                raise ValueError("contract key changed")
            yield key, group, op


def _errors(root):
    return [row for row in rows(root) if row["event"].endswith("_error")]


def inspection(root, registration, state):
    cfg, env = registration["config"], registration["environment"]
    groups = {}
    for key, group, op in _groups(state):
        info = dict(contract=op, calls=len(group["calls"]), samples=list(group["inputs"]),
                    baseline=group["baseline"]["backend"], tools={})
        try:
            native = physical(op)
            info["physical"] = {k: native[k] for k in ("m", "n", "k", "slabs", "staging", "workspace")}
            for name, options in cfg["tools"].items():
                status, reason = policy.eligibility(op, options, env["tools"][name])
                info["tools"][name] = dict(status=status, reason=reason, discovery=discovery_key(native, name))
        except Unsupported as exc:
            info["blocked"] = str(exc)
        groups[key] = info
    return dict(run=str(root), mode="inspect", device=env["device"],
                missing=sorted(set(cfg["precisions"]) - state["capture"].keys()),
                requests={p: c["request"] for p, c in state["capture"].items()},
                groups=groups, errors=_errors(root))


def _sample_tag(call):
    site, step = call
    return f"{site.rsplit('.', 1)[-1]}/{step}"


def _check_screen(row, group, registration):
    op = group["contract"]
    policy = registration["config"]["measurement"]
    base = identity(group["baseline"])
    if not group["calls"] or row["id"] == base or (
            registration["schema"] >= 3 and row.get("input") != _sample_tag(group["calls"][0])):
        raise ValueError("invalid screen candidate or input")
    check_evidence(op, group["inputs"], row.get("numeric"), row.get("backend"), policy)
    check_measurement(row.get("timing"), {base, row["id"]}, "screen", op["phase"], policy)


def _tool_stats(root, state, registration, details):
    strict = registration.get("schema", 1) >= 2
    stats = defaultdict(Counter)
    evidence = defaultdict(set)
    screens = defaultdict(dict)
    observations = defaultdict(list)
    returned = {}
    problems = {}
    groups = {}
    if strict:
        for key, group, op in _groups(state):
            groups[key] = group
            try:
                native = physical(op)
            except Unsupported:
                continue
            problems[discovery_key(native, "cutlass")] = native
    for row in rows(root):
        event, key = row["event"], row.get("key")
        if event == "screen":
            if strict:
                _check_screen(row, groups[key], registration)
            # Retain only a receipt, not all samples from every search attempt.
            screens[key][row["id"]] = (row.get("backend"), row.get("source"), digest(row) if strict else None)
        if row.get("backend") == "model":
            continue  # baseline recommendations never count as search evidence
        if details and event in ("catalog", "pruning", "heuristic", "native", "skipped", "no_result",
                                  "triton_timings", "capability_gap", "dlight_error"):
            observations[key].append({k: v for k, v in row.items() if k not in ("key", "time_ns", "backend")})
        if event == "profiler":
            counts = stats[key]
            configs = {}
            counts["invocations"] += 1
            if row["exit"]:
                counts["failed"] += 1
                counts[f"exit_{row['exit']}"] += 1
            if strict:
                from ..backends.cutlass import timed_rows
                if row.get("sha256") and file_hash(root / row["csv"]) != row["sha256"]:
                    raise ValueError("Profiler CSV changed")
                counts["rows"] += row["rows"]
                counts["malformed"] += row["malformed"]
                counts["valid_timings"] += row["valid_timings"]
                counts["missing_csv"] += int(not row.get("sha256"))
                if not row["exit"] and row.get("sha256"):
                    configs, total, bad = timed_rows(root / row["csv"], problems[key], row["view"])
                    if (total, bad, len(configs)) != (row["rows"], row["malformed"], row["valid_timings"]):
                        raise ValueError("Profiler counts differ from the recorded CSV")
                    evidence[key].update(configs)
                counts["empty_success"] += int(not row["exit"] and not row["valid_timings"])
            if details:
                item = {k: row[k] for k in ("event", "exit", "view", "csv", "rows", "valid_timings", "diagnostic")
                        if k in row}
                item["requested"] = [arg for arg in row["command"] if arg.startswith(
                    ("--split_k_", "--swizzle_size=", "--raster_order=", "--cluster_"))]
                if strict:
                    item["reported"] = {k: sorted({c[k] for c in configs.values()})
                                        for k in ("split", "parallel", "swizzle", "raster")}
                observations[key].append(item)
        elif event == "unbound":
            stats[key]["unbound"] += 1
        elif event == "heuristic":
            stats[key]["queries"] += 1
            stats[key]["zero_recommendations"] += int(row["returned"] == 0)
            stats[key]["failed"] += int(bool(row["status"]))
            stats[key]["possibly_truncated"] = int(row.get("possibly_truncated", False))
            returned[key] = row["returned"] if not row["status"] else 0
        elif event == "recommended" and "token" in row:
            if 0 <= row.get("rank", -1) < returned.get(key, 0) and not row.get("fast_accum"):
                evidence[key].add(row["token"])
        elif event == "rejected" and "rank" in row:
            stats[key]["rejected_algorithms"] += 1
    return stats, evidence, screens, observations


def _check_sources(state, evidence):
    for key, batch in state["discovery"].items():
        name = batch["backend"]
        for data in batch["implementations"]:
            if data["backend"] != name or data["source"] == "baseline":
                raise ValueError("tool/source mismatch")
            if name not in ("cutlass", "cublaslt"):
                continue
            cfg = data["config"]
            if data["source"] != "upstream" or cfg.get("level") != "P0" or cfg.get("fast_accum"):
                raise ValueError("unexpected extended implementation")
            if name == "cutlass":
                from ..backends.cutlass import nomination
                source = nomination(cfg)
            else:
                source = cfg["token"]
            if source not in evidence[key]:
                raise ValueError(f"no {name} nomination for this implementation")


def _check_comparison(registration, group, offered, screens, formal, replay):
    for i, (backend, source, _) in screens.items():
        if i not in offered or (backend, source) != (offered[i]["backend"], offered[i]["source"]):
            raise ValueError("screen lacks matching discovery evidence")
    if not formal:
        if replay:
            raise ValueError("replay lacks formal comparison")
        return

    op, inputs = group["contract"], group["inputs"]
    policy = registration["config"]["measurement"]
    base, finalists = formal["baseline"], formal["finalists"]
    selected = set(finalists) - {base}
    if (base != identity(group["baseline"]) or finalists.get(base) != group["baseline"]
            or not selected <= screens.keys() or any(finalists[i] != offered[i] for i in selected)):
        raise ValueError("finalist lacks matching baseline, discovery or screen evidence")
    if (not group["calls"] or formal.get("precision") != op["precision"]
            or formal.get("input") != _sample_tag(group["calls"][0])
            or inputs.keys() != set(map(_sample_tag, group["calls"]))):
        raise ValueError("formal input differs from captured samples")
    for hashes in inputs.values():
        if (not isinstance(hashes, list) or len(hashes) != len(op["inputs"])
                or not all(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h) for h in hashes)):
            raise ValueError("incomplete captured input fingerprints")
    if registration["schema"] >= 3:
        if formal.get("capture_sha256") != digest(group):
            raise ValueError("formal comparison belongs to a different capture")
        if formal.get("screen_sha256") != {i: screens[i][2] for i in selected}:
            raise ValueError("formal comparison belongs to different screens")
    check_evidence(op, inputs, formal.get("numeric"), group["baseline"]["backend"], policy)
    check_measurement(formal.get("timing"), finalists.keys(), "formal", op["phase"], policy)
    if replay:
        if replay.get("formal_sha256") != digest(formal):
            raise ValueError("replay belongs to a different comparison")
        if type(replay.get("verified")) is not int or replay["verified"] != len(group["calls"]):
            raise ValueError("incomplete replay call coverage")
        check_measurement(replay.get("timing"), finalists.keys(), "replay", op["phase"], policy)


def coverage(root, registration, state, details):
    strict = registration.get("schema", 1) >= 2
    stats, evidence, screens, observations = _tool_stats(root, state, registration, details)
    if strict:
        _check_sources(state, evidence)
    tools = defaultdict(Counter)
    for key, batch in state["discovery"].items():
        counts = tools[batch["backend"]]
        counts.update(stats[key])
        counts["discoveries"] += 1
        counts["exported"] += len(batch["implementations"])
    captures = state["capture"].values()
    counts = Counter(observed=sum(c["request"]["observed_contracts"] for c in captures),
                     selected=0, calls=0, replayed_calls=0, published_calls=0)
    groups = {}
    for key, group, op in _groups(state):
        calls = len(group["calls"])
        counts.update(selected=1, calls=calls)
        info = dict(precision=op["precision"], phase=op["phase"], family=op["family"],
                    shape=[op["m"], op["n"], op["k"]], calls=calls, tools={})
        offered = {}
        try:
            native = physical(op)
        except Unsupported as exc:
            native = None
            info["blocked"] = str(exc)
        for name in registration["config"]["tools"]:
            uid = discovery_key(native, name) if native else None
            batch = state["discovery"].get(uid)
            if batch is None:
                info["tools"][name] = dict(status="not_run")
                continue
            candidates = batch["implementations"]
            offered.update((identity(c), c) for c in candidates)
            info["tools"][name] = dict(status=batch["status"], reason=batch["reason"],
                                       discovery=uid, offered=len(candidates), **stats[uid])
        formal, replay = state["formal"].get(key), state["replay"].get(key)
        if strict:
            _check_comparison(registration, group, offered, screens[key], formal, replay)
        info["screened"] = len(screens[key])
        if replay:
            info["decision"] = replay["decision"]["status"]
            counts["replayed_calls"] += replay["verified"]
            if replay["decision"]["selected"] is not None:
                counts["published_calls"] += calls
        if not offered:
            counts["without_tool_export"] += 1
        if details:
            groups[key] = info
    report = dict(**counts, tools=tools, errors=_errors(root))
    if details:
        report["groups"] = groups
        report["observations"] = observations
    return report
