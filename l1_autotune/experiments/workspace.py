"""Untimed workspace study using the registered Profiler pool and fresh Lt Heuristics."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from l1_autotune import guidance, hardware, records
from l1_autotune.backends import Context, Unsupported, cublaslt as lt, cutlass
from l1_autotune.contracts import digest, file_hash, physical
from l1_autotune.discovery import discovery_key
from l1_autotune.runtime import check_inputs


def changes(base, current):
    return dict(total=len(current), added=len(current - base), removed=len(base - current))


def inventory(root, reg):
    """Ignore contest results. Only installed-library Profiler rows enter the recheck."""
    library = reg["environment"]["tools"]["cutlass"]["library_sha256"]
    problems, batches, active = {}, {}, {}
    rejected = defaultdict(dict)
    pruned = 0
    bridges = {}
    for row in records.rows(root):
        key, event = row.get("key"), row["event"]
        if event == "capture":
            for k, group in row["groups"].items():
                op = group["contract"]
                if op["family"] == "matrix":
                    uid = discovery_key(physical(op), "matrix")
                    problems.setdefault(uid, {})[k] = op
        elif event == "profiler":
            active[key] = row["library_sha256"] == library
        elif event == "unbound" and active.get(key) and row["reason"] == "workspace exceeded":
            cfg = row["config"]
            rejected[key][cutlass.nomination(cfg)] = cfg
        elif event == "pruning" and active.get(key):
            pruned += row.get("parallel_workspace", 0)
        elif event == "discovery":
            batches[key] = row["implementations"]
            for item in row["implementations"]:
                if item["backend"] == "cutlass" and item["config"]["library_sha256"] == library:
                    bridges["cutlass"] = root / item["files"][0]
                elif item["backend"] == "cublaslt" and not item["config"].get("fast_accum"):
                    bridges["cublaslt"] = root / item["files"][0]
    return problems, batches, rejected, bridges, pruned


def heuristic(op, args, ctx, bridges):
    """Use the same two accumulation modes and duplicate rules as Native."""
    items = {}
    modes = lt._Accumulation() if op.get("allow_fp8_fast_accum") else None
    for fast in ((False, True) if modes else (False,)):
        plan = lt.Plan(op, bridges["fast"] if fast else bridges["cublaslt"])
        if plan.version != ctx.probed["version"]:
            raise ValueError("cuBLASLt runtime changed")
        if op["precision"] == "FP8":
            plan.check_mode(fast)
        for route, index, _ in lt._indices(plan, args, ctx, fast, op, op["workspace"], modes):
            cfg, size = plan.algorithm(index)
            if modes and modes.duplicate(fast, route, cfg, size):
                continue
            items[digest([fast, cfg["token"]])] = size
    return items


def query(root, budgets):
    import torch
    reg = records.verified_registration(root)
    env = reg["environment"]
    installed = env["tools"]["cutlass"]["library_sha256"]
    if hardware.device() != env["device"] or cutlass.library(cutlass._paths()[1])[1] != installed:
        raise ValueError("device or installed CUTLASS library changed")
    problems, batches, rejected, bridges, pruned = inventory(root, reg)
    source = (root / reg.get("discovery_source", {}).get("root", ".")).resolve()
    lt.WORKER_HINTS = True
    details = []
    for uid, groups in problems.items():
        op = physical(next(iter(groups.values())))
        if op["workspace"] != budgets[0] << 20 or op["boundary"] != "raw_gemm":
            raise ValueError("first budget must match the registered raw GEMM contract")
        # Layout and real device addresses suffice for descriptor queries. No GEMM launches.
        args = tuple(torch.empty_strided(t["shape"], t["stride"], dtype=getattr(torch, t["dtype"]),
                                         device="cuda") for t in op["inputs"])
        check_inputs(op, args)
        if op.get("allow_fp8_fast_accum") and "fast" not in bridges:
            for path in sorted((source / "artifacts").glob("lt-*.so")):
                try:
                    lt.Plan(op, path).check_mode(True)
                except Unsupported:
                    continue
                bridges["fast"] = path
                break
        keys = {k for g in groups.values() for k in guidance.batches(reg, g, "cutlass")}
        cut = {cutlass.nomination(i["config"]): i["workspace"] for k in keys for i in batches[k]
               if i["config"]["library_sha256"] == installed}
        invalid = {nom: cfg for k in keys for nom, cfg in rejected[k].items()}
        requirements = Counter()
        logs = []
        def record(event, **fields):
            if event == "heuristic":
                logs.append(fields)
        ctx = Context(root, env["device"], {"custom_find": False}, record, env["tools"]["cublaslt"])
        for nom, cfg in invalid.items():
            size = cutlass.U()
            cutlass._binder(op, cfg, ctx, bridges["cutlass"])(args, None, size, True)
            cut[nom] = size.value
            kind = "stream" if cfg["stream_k"] else "parallel" if cfg["parallel"] else "serial"
            requirements[kind, cfg["split"], size.value] += 1
        cases = []
        for mib in budgets:
            cap = mib << 20
            accepted = {k for k, size in cut.items() if size <= cap}
            recommended = heuristic(dict(op, workspace=cap), args, ctx, bridges)
            if not cases:
                base_cut, base_lt = accepted, recommended.keys()
            cases.append(dict(mib=mib, cutlass=changes(base_cut, accepted),
                              heuristic=changes(base_lt, recommended.keys()), tokens=recommended))
        details.append(dict(problem=uid, contracts=list(groups), precision=op["precision"],
                            calibration=op.get("calibration"),
                            shape=[op[k] for k in ("m", "n", "k")], caps=cases, queries=logs,
                            rechecked=[dict(kind=k, split=s, bytes=n, count=c)
                                       for (k, s, n), c in sorted(requirements.items())]))
        del args
    return dict(mode="workspace_query", source=root.name, ledger=file_hash(root / "results.jsonl"),
                source_code=reg["code"], query_code=file_hash(__file__), budgets_mib=budgets,
                bridges={k: file_hash(p) for k, p in bridges.items()}, device=env["device"],
                parallel_pruned_before_profiler=pruned, problems=details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--mib", nargs="+", type=int, default=[256, 512, 1024, 2048])
    parser.add_argument("--output", type=Path, help="write JSON separately from native library diagnostics")
    args = parser.parse_args()
    data = query(args.source.resolve(), args.mib)
    if args.output:
        with args.output.open("x") as out:
            json.dump(data, out, sort_keys=True)
    else:
        print(json.dumps(data, sort_keys=True))
