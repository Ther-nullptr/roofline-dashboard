"""Offline views of the same recorded calls, from input inspection to publication."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, mean
import re

from .. import guidance, policy
from ..backends import Unsupported
from ..contracts import binding_key, role_for, digest, file_hash, physical
from ..discovery import discovery_key
from ..records import rows
from ..runtime import identity
from .numerics import check_evidence, eligible_ids, sample_seed, error_contract, passes, strict_policy
from .timing import _valid_series, check_measurement, select_winner, selection, stability


def _groups(state):
    for precision, capture in state["capture"].items():
        for key, group in capture["groups"].items():
            op = group["contract"]
            if key != binding_key(op, group.get("role")) or precision != op["precision"]:
                raise ValueError("contract key changed")
            yield key, group, op


def _errors(root):
    return [row for row in rows(root) if row["event"].endswith("_error")]


def inspection(root, registration, state):
    cfg, env = registration["config"], registration["environment"]
    groups = {}
    for key, group, op in _groups(state):
        info = dict(contract=op, calls=len(group["calls"]), samples=list(group["inputs"]),
                    baseline=(group["baseline"] or {}).get("backend"), tools={})
        if group.get("role"):
            info["role"] = group["role"]
        if op["family"] == "matrix":
            info["ops"] = 2 * op["m"] * op["n"] * op["k"]
            info["parallel_partial_bytes"] = 4 * op["m"] * op["n"]
        for name, options in cfg["tools"].items():
            try:
                native = physical(op, name)
            except Unsupported as exc:
                info["tools"][name] = dict(status="unsupported", reason=str(exc))
                continue
            layout = {k: native[k] for k in ("m", "n", "k", "slabs", "staging", "workspace")}
            if "path" not in native:
                info["physical"] = layout
            status, reason = policy.eligibility(op, options, env["tools"][name])
            info["tools"][name] = dict(status=status, reason=reason, discovery=discovery_key(native, name, options),
                                       physical=layout, path=native.get("path", "default"))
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
    if row.get("timing", {}).get("shortened"):
        if (registration["schema"] < 5 or not registration["config"].get("adaptive_screen")
                or row["backend"] not in ("cutlass", "cutlass_evt") or policy["warmup"] >= policy["screen"]):
            raise ValueError("unexpected shortened screen")
        policy = dict(policy, screen=policy["warmup"])
    check_measurement(row.get("timing"), {base, row["id"]}, "screen", op["phase"], policy)


def _tool_stats(root, state, registration, details, deep):
    strict = registration.get("schema", 1) >= 2
    stats = defaultdict(Counter)
    evidence = defaultdict(set)
    screens = defaultdict(dict)
    observations = defaultdict(list)
    returned, truncated = {}, {}
    pending, first_batch = {}, {}
    problems = {}
    groups = {}
    if strict:
        for key, group, op in _groups(state):
            if registration.get("schema", 1) >= 5 and (not group["calls"] or any(
                    group.get("role") != role_for(op, site) for site, _ in group["calls"])):
                raise ValueError("projection differs from recorded calls")
            groups[key] = group
            if bool(op.get("allow_fp8_fast_accum")) != bool(
                    op["family"] == "matrix" and op["precision"] == "FP8"
                    and registration["config"].get("allow_fp8_fast_accum")):
                raise ValueError("FP8 contract differs from registration")
            for backend in guidance.tools(registration):
                try:
                    native = physical(op, backend)
                    work = guidance.batches(registration, op, backend)
                    for uid in work:
                        problems[uid] = native
                        first_batch[uid] = next(iter(work))
                except Unsupported:
                    continue
    for row in rows(root):
        event, key = row["event"], row.get("key")
        if event == "shortlist" and "deferred" in row:
            stats[key]["initially_deferred"] = len(row["deferred"]) if isinstance(row.get("deferred"), list) else row.get("deferred", 0)
        if event == "drift_retry":
            stats[key]["drift_retries"] += 1
            if details:
                observations[key].append(row)
        if event in ("qualification_rejected", "budget_exhausted"):
            stats[key, row["backend"]][event] += 1
        if event in ("qualification_rejected", "replay_rejected") and details:
            observations[key].append({k: v for k, v in row.items() if k not in ("key", "time_ns")})
        if event == "rejected" and "id" in row and details:
            observations[key].append(dict(event=event, backend=row["backend"], id=row["id"], reason=row["reason"],
                                          numeric=row.get("numeric")))
        if event == "screen":
            if registration.get("schema", 1) >= 9:
                screens[key][row["id"]] = row["backend"]
                continue
            if strict:
                _check_screen(row, groups[key], registration)
            if row.get("timing", {}).get("shortened"):
                stats[key, row["backend"]]["shortened"] += 1
            # Retain only a receipt, not all samples from every search attempt.
            screens[key][row["id"]] = (row.get("backend"), row.get("source"), digest(row) if strict else None)
        if details and event in ("mode_error", "model_control"):
            observations[key].append(row)
        if row.get("backend") == "model":
            continue  # baseline recommendations never count as search evidence
        if details and event in ("catalog", "pruning", "nvmmh", "heuristic", "custom_find", "lt_limited", "lt_combinations", "lt_fast_accum", "native", "skipped", "no_result",
                                  "triton_clock", "triton_timings", "capability_gap", "generation_failure", "compile_failure",
                                  "unbound", "dlight_error"):
            observations[key].append({k: v for k, v in row.items() if k not in ("key", "time_ns", "backend")})
        if event in ("heuristic", "lt_limited", "lt_combinations") and "accepted" in row:
            rejected = sum(row["rejected_by_status"].values()) + row["workspace_exceeded"] + row["reduction_rejected"]
            if row["count"] != row["accepted"] + row["duplicates"] + rejected:
                raise ValueError("cuBLASLt combination counts disagree")
            stats[key]["rejected_algorithms"] += rejected
            for field in ("duplicates", "workspace_exceeded", "reduction_rejected"):
                stats[key][field] += row[field]
            for code, n in row["rejected_by_status"].items():
                stats[key][f"rejected_status_{code}"] += n
        if event == "profiler":
            counts = stats[key]
            configs = {}
            counts["invocations"] += 1
            if row["exit"]:
                counts["failed"] += 1
                counts[f"exit_{row['exit']}"] += 1
            if strict:
                from ..backends.cutlass import timed_rows
                if deep and row.get("sha256") and file_hash(root / row["csv"]) != row["sha256"]:
                    raise ValueError("Profiler CSV changed")
                counts["rows"] += row["rows"]
                counts["malformed"] += row["malformed"]
                counts["valid_timings"] += row["valid_timings"]
                counts["missing_csv"] += int(not row.get("sha256"))
                if deep and not row["exit"] and row.get("sha256"):
                    configs, total, bad = timed_rows(root / row["csv"], problems[key], row["view"])
                    if (total, bad, len(configs)) != (row["rows"], row["malformed"], row["valid_timings"]):
                        raise ValueError("Profiler counts differ from the recorded CSV")
                    if registration.get("schema", 1) >= 4:
                        evidence[key].update((row["library_sha256"], token) for token in configs)
                    else:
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
        elif event == "pruning":
            for field in ("parallel_workspace", "equivalence_splits", "equivalence_compile_swizzles",
                          "equivalence_runtime_axes", "parallel_unbound"):
                if field in row:
                    stats[key][field] += row[field]
        elif event in ("generation_failure", "compile_failure", "capability_gap"):
            stats[key][event] += 1
        elif event == "evt_export":
            if not 0 < row["profiler_ms"] < float("inf"):
                raise ValueError("invalid EVT time")
            evidence[key].add((row["id"], row["generated_sha256"]))
        elif event == "unbound":
            stats[key]["unbound"] += 1
        elif event == "triton_timings":
            stats[key]["valid_timings"] += row["valid"]
            stats[key]["attempted"] += row["attempted"]
        elif event == "heuristic":
            stats[key]["queries"] += 1
            stats[key]["zero_recommendations"] += int(row["returned"] == 0)
            stats[key]["failed"] += int(bool(row["status"]))
            truncated[key, row.get("fast_accum", False)] = bool(row.get("possibly_truncated", False))
            returned[key, row.get("fast_accum", False)] = row["returned"] if not row["status"] else 0
        elif event == "custom_find":
            stats[key]["algorithm_ids"] += len(row["ids"])
        elif event == "lt_fast_accum":
            stats[key]["fast_accum_" + row["effect"]] += 1
            stats[key]["merged_fast_accum"] += row["merged"]
            stats[key]["reused_expansions"] += int(row["reused_expansion"])
        elif event == "lt_limited":
            stats[key]["limited_queries"] += 1
            stats[key]["limited_accepted"] += row["accepted"]
        elif event == "lt_combinations":
            base = first_batch.get(key, key)
            pending[base, row.get("fast_accum"), row.get("algo")] = key, row.get("incomplete", False)
            stats[key]["cap_errors"] += row.get("cap_errors", 0)
            stats[key]["combinations"] += row["count"]
            stats[key]["init_failures"] += int(bool(row["status"]))
        elif event == "enumerated":
            evidence[key].add(("capability_enumeration", row["fast_accum"], row["token"]))
        elif event == "recommended" and "token" in row:
            mode = row.get("fast_accum", False)
            if 0 <= row.get("rank", -1) < returned.get((key, mode), 0):
                evidence[key].add((mode, row["token"]))
        elif event == "rejected" and "rank" in row:
            stats[key]["rejected_algorithms"] += 1
    for key, incomplete in pending.values():
        stats[key]["incomplete_ids"] += int(incomplete)
    for (key, _), value in returned.items():
        stats[key]["recommendations"] += value
    for (key, _), value in truncated.items():
        stats[key]["possibly_truncated"] |= int(value)
    return stats, evidence, screens, observations, problems


def _check_sources(root, state, evidence, problems, registration):
    from ..backends import check_route
    for key, batch in state["discovery"].items():
        name = batch["backend"]
        op = problems[key]
        raw = (guidance.batches(registration, op, name)[key] if "guided" in registration
               else registration["config"]["tools"][name])
        opts = policy.tool_options(raw, op.get("phase"), op.get("precision"))
        for data in batch["implementations"]:
            if data["backend"] != name or data["source"] == "baseline":
                raise ValueError("tool/source mismatch")
            if name not in ("cutlass", "cutlass_evt", "cublaslt") and not (name == "triton" and registration["schema"] >= 10):
                continue
            cfg = data["config"]
            check_route(problems[key], name, data["source"], cfg, opts)
            if name == "triton":
                continue
            if name == "cutlass_evt":
                source = (identity(data), cfg["generated_sha256"])
                path = "artifacts/" + cfg["generated_sha256"] + ".h"
                if file_hash(Path(root) / path) != cfg["generated_sha256"]:
                    raise ValueError("generated EVT source changed")
            elif name == "cutlass":
                from ..backends.cutlass import nomination
                from ..backends.cutlass import extension_name
                tool = registration["environment"]["tools"][name]
                if cfg.get("embedded"):
                    tool = registration["cutlass_build"]
                    if data["sha256"].get("artifacts/cutlass/native_gemm.so") != tool["library_sha256"]:
                        raise ValueError("supplemental Manifest differs from registration")
                meta = tool.get("schedules", {}).get(cfg["kernel"], {})
                if (bool(cfg.get("schedule_variant")) != bool(meta.get("variant")) or
                        cfg.get("compile_swizzle") != meta.get("swizzle") or
                        (extension_name(cfg["kernel"]) and not meta.get("variant"))):
                    raise ValueError("schedule differs from the registered library")
                if "library_sha256" in tool and cfg.get("library_sha256") != tool["library_sha256"]:
                    raise ValueError("CUTLASS library differs from registration")
                source = nomination(cfg)
                if registration["schema"] >= 4:
                    source = (cfg["library_sha256"], source)
            else:
                source = (cfg.get("fast_accum", False), cfg["token"])
                if data["source"] == "capability_enumeration":
                    source = (data["source"], *source)
            if source not in evidence[key]:
                raise ValueError(f"no {name} nomination for this implementation")


def _check_calls(row, ids, group, finalists, policy, stage):
    checks, calls, op = row.get("checks", {}), group["calls"], group["contract"]
    if checks.keys() != ids:
        raise ValueError(f"wrong {stage} numeric participants")
    for i, receipts in checks.items():
        if not isinstance(receipts, list) or len(receipts) != len(calls):
            raise ValueError(f"incomplete {stage} numerical coverage")
        check_evidence(op, dict.fromkeys(range(len(calls))), dict(enumerate(receipts)),
                       finalists[i]["backend"], policy)
        if op["family"] == "matrix" and any(
                receipt.get("seed") != sample_seed(stage, *call) for call, receipt in zip(calls, receipts)):
            raise ValueError(f"{stage} reference sample differs from captured call")


def _summary(checks, calls):
    result = {}
    for i, items in checks.items():
        entry = result[i] = dict(calls=len(items))
        if "exact_bytes" in items[0]:
            entry["exact_bytes"] = sum(r["exact_bytes"] for r in items)
            continue
        for field in ("points", "int32_checked"):
            entry[field] = sum(r[field] for r in items)
        for field in ("relative_l2", "peak"):
            j = max(range(len(items)), key=lambda j: items[j][field])
            site, step = calls[j]
            entry[field] = dict(value=items[j][field], site=site, step=step, seed=items[j]["seed"])
    return result


def _after_failures(group, formal, profile, samples, limits):
    samples = {i: v for i, v in samples.items() if i not in formal.get("reserves", {})}
    choice = selection(samples, limits["tie"])
    for row in formal.get("backfills", {}).get(profile, []):
        score, site, step = row["numeric"], row["site"], row["step"]
        if (row["failed"] != choice["selected"] or [site, step] not in group["calls"]
                or score["seed"] != sample_seed("static", site, step)
                or score["kind"] != "matrix_error" or passes(score, limits)):
            raise ValueError("invalid forward failure evidence")
        samples = {i: ts for i, ts in samples.items() if i != row["failed"]}
        if "reserve" in row:
            item = row["reserve"]
            if samples or not all(passes(x, limits) for x in item["checks"]):
                raise ValueError("invalid reserve")
            samples[item["id"]] = item["samples"]
        choice = selection(samples, limits["tie"])
        if choice != row["choice"]:
            raise ValueError("forward backfill changed the ranking")
    return choice


def _check_raw(group, offered, screens, formal, replay, policy, *, shared=False):
    if not formal:
        if replay:
            raise ValueError("replay lacks selection")
        return
    op, finalists = group["contract"], formal["finalists"]
    if op["family"] != "matrix":
        offered = {**offered, identity(group["baseline"]): group["baseline"]}
    if any(offered.get(i) != data for i, data in finalists.items()):
        raise ValueError("unregistered finalist")
    if formal["input"] not in group["inputs"]:
        raise ValueError("different canonical input")
    _check_calls(formal, finalists.keys(), group, finalists, policy, "qualification")
    fixed = len(finalists) == 1 and next(iter(finalists.values()))["backend"] == "model"
    samples = formal["timing"]["samples_ms"]
    count = policy["formal"] if len(finalists) > 1 or "replay" not in policy else policy["replay"]
    reserves = formal.get("reserves", {})
    if "replay" not in policy and finalists and not fixed:
        expected = "l2_sweep" if op["phase"] == "decode" else "warm"
        if formal["timing"].get("mode") != expected:
            raise ValueError("wrong formal cache mode")
    elif formal["timing"].get("mode") == "short":
        count = policy["short"]
    if fixed:
        choice = dict(status="fixed_operator", selected=next(iter(finalists)))
    else:
        if (samples.keys() != finalists.keys() or not all(_valid_series(ts, policy["short"] if i in reserves else count) for i, ts in samples.items())
                or "screen" in policy and len(finalists) > 1 and not finalists.keys() <= screens.keys()):
            raise ValueError("incomplete formal measurements")
        if shared or "nominees" in formal:
            nominees = formal["nominees"]
            if {i for ids in nominees.values() for i in ids} != finalists.keys() - reserves.keys():
                raise ValueError("formal participants differ from nominations")
            ids = nominees["loose"]
            if shared and op["family"] == "matrix":
                ids = eligible_ids(formal["checks"], group["calls"], policy)
                if ids != finalists.keys():
                    raise ValueError("finalist exceeds Loose numerical limits")
            samples = {i: samples[i] for i in ids}
        choice = _after_failures(group, formal, "loose", samples, policy)
    if choice != formal["selection"]:
        raise ValueError("formal selection changed")
    if replay:
        uid = choice["selected"]
        if not uid or replay["id"] != uid:
            raise ValueError("replay changed the winner")
        check_evidence(op, group["inputs"], {formal["input"]: replay["numeric"]}, finalists[uid]["backend"], policy)
        if not fixed:
            times = replay["timing"]["samples_ms"]
            if times.keys() != {uid} or not _valid_series(times[uid], policy["replay"]):
                raise ValueError("incomplete winner replay")
            actual = stability(samples[uid], times[uid], policy["drift"])
            if any(replay[k] != v for k, v in actual.items()):
                raise ValueError("incorrect winner drift")


def _check_strict(group, formal, replay, policy, *, shared=False):
    limits = strict_policy(policy, group["contract"]["precision"])
    ids = formal["nominees"]["strict"]
    samples = formal["timing"]["samples_ms"]
    eligible = eligible_ids(formal["checks"], group["calls"], limits)
    if not eligible.issuperset(ids):
        raise ValueError("Strict nomination exceeds numerical limits")
    if shared:
        ids = eligible
    choice = _after_failures(group, formal, "strict", {uid: samples[uid] for uid in ids}, limits)
    if choice != formal["strict_selection"]:
        raise ValueError("Strict selection changed")
    if replay:
        uid = choice["selected"]
        if uid is None or replay["id"] != uid:
            raise ValueError("Strict winner changed")
        check_evidence(group["contract"], group["inputs"], {formal["input"]: replay["numeric"]},
                       formal["finalists"][uid]["backend"], limits)
        times = replay["timing"]["samples_ms"]
        if times.keys() != {uid} or not _valid_series(times[uid], limits["replay"]):
            raise ValueError("incomplete Strict replay")


def _check_comparison(registration, group, offered, screens, formal, replay):
    if registration["schema"] >= 9:
        return _check_raw(group, offered, screens, formal, replay, registration["config"]["measurement"],
                          shared=registration["schema"] >= 12)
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
    if registration["schema"] == 5 and formal.get("qualified") != {i: len(group["calls"]) for i in selected}:
        raise ValueError("incomplete qualification")
    check_evidence(op, inputs, formal.get("numeric"), group["baseline"]["backend"], policy)
    check_measurement(formal.get("timing"), finalists.keys(), "formal", op["phase"], policy)
    single = registration["schema"] >= 6
    if single:
        _check_calls(formal, finalists.keys(), group, finalists, policy, "qualification")
        if formal.get("selection") != select_winner(formal, op, policy):
            raise ValueError("formal selection changed")
    if replay:
        if replay.get("formal_sha256") != digest(formal):
            raise ValueError("replay belongs to a different comparison")
        winner = replay["id"] if "id" in replay else replay["decision"]["selected"]
        if registration["schema"] >= 4 and winner and op["family"] == "matrix":
            extra = replay.get("additional_inputs", {})
            if extra.keys() != inputs.keys() - {formal["input"]}:
                raise ValueError("missing or unexpected role replay")
            for timing in extra.values():
                check_measurement(timing, {winner} if single else {base, winner}, "replay", op["phase"], policy)
        if type(replay.get("verified")) is not int or replay["verified"] != len(group["calls"]):
            raise ValueError("incomplete replay call coverage")
        failed = replay.get("disqualified", {})
        if failed and (registration["schema"] < 5 or not failed.keys() <= selected or not all(failed.values())):
            raise ValueError("invalid replay exclusions")
        ids = finalists.keys() - failed.keys()
        if single:
            ids = {formal["selection"]["selected"]}
            _check_calls(replay, ids, group, finalists, policy, "replay")
        check_measurement(replay.get("timing"), ids, "replay", op["phase"], policy)


def _stages(candidates, screens, formal, replay, fp8):
    """Count only this tool's nominations, even when one matches the model baseline."""
    by_route = defaultdict(Counter)
    for candidate in candidates:
        uid = identity(candidate)
        cfg = candidate["config"]
        route = cfg.get("level", candidate["source"])
        if fp8:
            route += "/fast" if cfg.get("fast_accum") else "/regular"
        valid = uid in screens
        finalist = formal is not None and uid in formal["finalists"]
        by_route[route].update(exported=1, screened=int(valid), formal=int(finalist),
                               replay=int(finalist and replay is not None and uid in replay["timing"]["samples_ms"]),
                               selected=int(finalist and replay is not None and uid == replay.get("id", replay.get("decision", {}).get("selected"))))
    return dict(by_route)


def _axes(candidates, screens):
    """Report joint configurations. Never infer an unobserved Cartesian product."""
    from .contest import scheduler
    axes = defaultdict(Counter)
    for c in candidates:
        cfg = c["config"]
        if c["backend"] in ("cutlass", "cutlass_evt"):
            fields = dict(tile=cfg.get("tile"), stages=cfg.get("stages"), scheduler=scheduler(cfg),
                          compile_swizzle=cfg.get("compile_swizzle"), split=cfg.get("split"),
                          effective_split=cfg.get("effective_split"), reported_swizzle=cfg.get("swizzle"),
                          reported_raster=cfg.get("raster"), transpose=cfg.get("transpose"))
        elif c["backend"] == "cublaslt":
            fields = dict(zip(("algo", "tile_id", "stages_id", "split", "reduction"), cfg.get("attributes", [])))
            fields["cta_swizzle"] = cfg.get("swizzle")
            fields["custom_option"] = cfg.get("custom_option")
        elif c["backend"] == "triton":
            fields = dict(cfg.get("constants", {}), stages=cfg.get("stages"), warps=cfg.get("warps"))
        else:
            continue
        fields["fast_accum"] = cfg.get("fast_accum", False)
        token = tuple((k, tuple(v) if isinstance(v, list) else v) for k, v in fields.items() if v is not None)
        axes[token]["exported"] += 1
        if screens is not None:
            axes[token]["screened"] += int(identity(c) in screens)
    return [dict(fields, **counts) for fields, counts in axes.items()]


def _role_times(op, formal, replay):
    winner = replay["id"] if "id" in replay else replay["decision"]["selected"]
    timings = {formal["input"]: replay["timing"], **replay.get("additional_inputs", {})}
    result = {}
    for tag, timing in timings.items():
        samples = timing["samples_ms"][winner]
        work = 2 * op["m"] * op["n"] * op["k"] / 1e9
        result[tag] = dict(samples=len(samples), p50_ms=median(samples),
                           unit="TOPS" if op["precision"].startswith("INT") else "TFLOP/s",
                           mean=mean(work / ms for ms in samples), maximum=work / min(samples))
    return result


def coverage(root, registration, state, details, *, deep=True):
    strict = registration.get("schema", 1) >= 2
    source = Path(registration["parent"]["root"]) if "parent" in registration else root
    stats, evidence, screens, observations, problems = _tool_stats(source, state, registration, details, deep)
    if strict and deep:
        _check_sources(source, state, evidence, problems, registration)
    tools = defaultdict(Counter)
    ranked = registration.get("schema", 1) >= 9 and "screen" not in registration["config"]["measurement"]
    for key, batch in state["discovery"].items():
        counts = tools[batch["backend"]]
        counts.update(stats[key])
        counts["discoveries"] += 1
        counts["exported"] += len(batch["implementations"])
        if registration.get("schema", 1) >= 10:
            counts["ranked_times"] += len(batch.get("profiler_ms", {}))
            counts["search_seconds"] += batch["seconds"]
            counts.update("source_" + c["source"] for c in batch["implementations"])
    captures = state["capture"].values()
    counts = Counter(observed=sum(c["request"]["observed_contracts"] for c in captures),
                     selected=0, calls=0, replayed_calls=0, published_calls=0)
    groups = {}
    for key, group, op in _groups(state):
        calls = len(group["calls"])
        counts.update(selected=1, calls=calls)
        info = dict(precision=op["precision"], phase=op["phase"], family=op["family"],
                    shape=[op["m"], op["n"], op["k"]], calls=calls, tools={})
        if group.get("role"):
            info["role"] = group["role"]
        formal, replay = state["formal"].get(key), state.get("replay", {}).get(key)
        direct = registration.get("schema", 1) >= 15
        winner = formal["selection"]["selected"] if direct and formal else (replay or {}).get("id")
        offered = {}
        for name in guidance.tools(registration):
            try:
                keys = guidance.batches(registration, op, name)
            except Unsupported as exc:
                info["tools"][name] = dict(status="unsupported", reason=str(exc))
                continue
            if not keys or not keys.keys() <= state["discovery"].keys():
                info["tools"][name] = dict(status="not_run" if keys else "excluded")
                continue
            uid = next(reversed(keys))
            batch = state["discovery"][uid]
            by_batch = {k: guidance.candidates(registration, op, state["discovery"][k]) for k in keys}
            candidates = [c for items in by_batch.values() for c in items]
            ids = {identity(c): c for c in candidates}
            offered.update(ids)
            info["tools"][name] = dict(status=batch["status"], reason=batch["reason"],
                                       discovery=uid, offered=len(candidates), **stats[uid])
            if len(keys) > 1:
                batches = []
                total = Counter()
                for k in keys:
                    row = state["discovery"][k]
                    total.update(stats[k])
                    batches.append(dict(key=k, status=row["status"], reason=row["reason"],
                                        offered=len(by_batch[k]), **stats[k]))
                statuses = {entry["status"] for entry in batches}
                status = batch["status"] if len(statuses) == 1 else "mixed"
                info["tools"][name] = dict(status=status, batches=batches, offered=len(ids), **total)
            if ranked:
                passed = len(ids.keys() & formal["finalists"].keys()) if formal else 0
                rejected = stats[key, name]["qualification_rejected"]
                tested = formal.get("tested", {}).get(name, passed + rejected) if formal else rejected
                stages = dict(nominated=tested, qualified=passed,
                              timed=len(ids.keys() & formal["timing"]["samples_ms"].keys()) if formal else 0,
                              bound=int(winner in ids))
                short = state.get("shortlist", {}).get(key, {}).get("short")
                if short:
                    stages["short_timed"] = len(ids.keys() & short["samples_ms"].keys())
                    stages["short_rejected"] = len(ids.keys() & short["rejected"].keys())
                    stages["untested"] = len(ids) - stages["short_timed"] - stages["short_rejected"]
                    if formal:
                        stages["timed"] -= len(ids.keys() & formal.get("reserves", {}).keys())
                    if formal and formal["timing"].get("mode") == "short":
                        stages["timed"] = 0
                if formal and "strict_selection" in formal:
                    for mode in ("loose", "strict"):
                        stages[mode + "_nominated"] = len(ids.keys() & set(formal["nominees"][mode]))
                info["tools"][name].update(stages)
                tools[name].update(stages)
                tools[name].update(stats[key, name])
            if details and candidates:
                info["tools"][name]["axes"] = _axes(candidates, None if ranked else screens[key])
                info["tools"][name].update(stats[key, name])
                if not ranked:
                    info["tools"][name]["stages"] = _stages(
                        candidates, screens[key], formal, replay, op["precision"] == "FP8")
                info["tools"][name]["levels"] = dict(Counter(c["config"].get("level") for c in candidates))
                if op["precision"] == "FP8":
                    info["tools"][name]["accumulation"] = dict(Counter(
                        "fast" if c["config"].get("fast_accum") else "regular" for c in candidates))
        if strict:
            shortlist = state.get("shortlist", {}).get(key, {})
            if registration.get("schema", 1) >= 14 and op["family"] == "matrix" and offered and formal:
                short = shortlist["short"]
                times = short["samples_ms"]
                if (not times.keys() <= offered.keys() or not formal["finalists"].keys() <= times.keys()
                        or not all(_valid_series(v, registration["config"]["measurement"]["short"]) for v in times.values())):
                    raise ValueError("invalid joint short timing")
            _check_comparison(registration, group, offered, screens[key], formal, replay)
        if formal and registration.get("schema", 1) >= 11 and op["family"] == "matrix" and "strict_selection" not in formal:
            raise ValueError("missing Strict matrix selection")
        if formal and "strict_selection" in formal:
            pick = formal["strict_selection"]
            shared = pick["selected"] == formal["selection"]["selected"]
            other = replay if shared else state.get("strict_replay", {}).get(key)
            if shared and other and not passes(other["numeric"], strict_policy(registration["config"]["measurement"], op["precision"])):
                other = None
            _check_strict(group, formal, other, registration["config"]["measurement"],
                          shared=registration["schema"] >= 12)
            strict_id = pick["selected"] if direct else (other or {}).get("id")
            if strict_id:
                backend = formal["finalists"][strict_id]["backend"]
                tools[backend]["strict_bound"] += 1
            if details:
                info["strict_selection"] = pick
                info["strict_error_contract"] = error_contract(op, strict_policy(registration["config"]["measurement"], op["precision"]))
                if strict_id:
                    info["strict_winner"] = dict(id=strict_id, backend=backend,
                                                 source=formal["finalists"][strict_id]["source"])
        if not ranked:
            info["screened"] = len(screens[key])
        if details:
            info.update(stats[key])
            info["error_contract"] = error_contract(op, registration["config"]["measurement"]) if strict and "measurement" in registration["config"] else None
            info["inputs"] = sorted(group["inputs"])
            if formal and registration.get("schema", 1) >= 6:
                info["selection"] = formal["selection"]
                info["numeric"] = dict(qualification=_summary(formal["checks"], group["calls"]))
                if direct and winner:
                    info["winner"] = dict(id=winner, backend=formal["finalists"][winner]["backend"])
                if replay and "numeric" in replay:
                    info["numeric"]["replay"] = replay["numeric"]
                elif replay:
                    info["numeric"]["replay"] = _summary(replay["checks"], group["calls"])
        if replay:
            if details and replay.get("disqualified"):
                info["disqualified"] = replay["disqualified"]
            if "id" in replay:
                info["decision"] = formal["selection"]["status"]
                info["replay"] = {k: replay[k] for k in ("executable", "performance", "drift") if k in replay}
                counts["replayed_calls"] += 1
            else:
                info["decision"] = replay["decision"]["status"]
                counts["replayed_calls"] += replay["verified"]
            if (replay.get("id") or replay.get("decision", {}).get("selected")) is not None:
                counts["published_calls"] += calls
                if details and op["family"] == "matrix":
                    choice = replay["id"] if "id" in replay else replay["decision"]["selected"]
                    impl = formal["finalists"][choice]
                    info["winner"] = dict(id=choice, backend=impl["backend"], source=impl["source"])
                    info["role_timings"] = _role_times(op, formal, replay)
        if not offered:
            counts["without_tool_export"] += 1
        if details:
            groups[key] = info
    if registration.get("schema", 1) >= 15:
        counts.pop("replayed_calls")
    report = dict(**counts, tools=tools, errors=_errors(root), source_audit=deep and strict)
    if registration.get("cutlass_build"):
        build = registration["cutlass_build"]
        report["cutlass_build"] = dict(available=build["available"], reason=build.get("reason"),
                                       registered=len(build.get("schedules", {})))
    if details:
        report["groups"] = groups
        report["observations"] = observations
    return report
