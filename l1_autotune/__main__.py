"""python3 -B -m l1_autotune run --config l1_autotune/configs/llama3.json"""
import argparse
import json
from pathlib import Path
import sys

from . import hardware, pipeline, policy, runtime
from .contracts import DEFAULT, ROUTES, read_config


def _summary(entry):
    op, impl = entry["contract"], entry["implementation"]
    cfg = impl["config"]
    row = {field: op[field] for field in ("precision", "phase", "family", "m", "n", "k")}
    if entry.get("role"):
        row["role"] = entry["role"]
    row.update(backend=impl["backend"], source=impl["source"], level=cfg.get("level"), status=entry["status"])
    if op["family"] != "matrix":
        return row
    if op["precision"] == "FP8" and impl["backend"] in ("cutlass", "cutlass_evt", "cublaslt", "triton"):
        row["accumulation"] = "FastAccum" if cfg.get("fast_accum") else "regular"
    if impl["backend"] == "triton":
        row.update(constants=cfg["constants"], stages=cfg["stages"], warps=cfg["warps"])
    if impl["backend"] == "cublaslt":
        row.update(zip(("algo_id", "tile_id", "stages_id", "split", "reduction"), cfg["attributes"]))
        row["cta_swizzle"] = cfg.get("swizzle")
        row["custom_option"] = cfg.get("custom_option")
    if impl["backend"] in ("cutlass", "cutlass_evt"):
        row.update({k: cfg[k] for k in ("kernel", "origin", "tile", "stages", "compile_swizzle",
                                        "stream_k", "split", "parallel") if k in cfg})
        if "swizzle" in cfg:
            row.update(reported_swizzle=cfg["swizzle"], reported_raster=cfg["raster"])
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -B -m l1_autotune")
    commands = parser.add_subparsers(required=True, dest="command")
    for action in ("probe", "inspect", "run"):
        cmd = commands.add_parser(action)
        cmd.add_argument("--search", choices=("native", "extended"), help="override workload search mode")
        cmd.add_argument("--config", type=Path, default=DEFAULT, help="workload JSON file or - for stdin")
        cmd.add_argument("--policy", type=Path, help="agent search plan JSON file or - for stdin")
        cmd.add_argument("--precision", choices=ROUTES, help="run just this precision")
        if action != "probe":
            cmd.add_argument("--name", help="new directory name under runs/")
        if action == "run":
            mode = cmd.add_mutually_exclusive_group()
            mode.add_argument("--functional", action="store_true",
                              help="smoke only: check native results in a fresh process, without ranking or a table")
            mode.add_argument("--diagnostic", action="store_true",
                              help="measure for diagnosis only, with no deployment table")
    for action in ("resume", "verify"):
        cmd = commands.add_parser(action)
        cmd.add_argument("run", type=Path)
        if action == "verify":
            cmd.add_argument("--execute", action="store_true", help="also execute the table on real CUDA inputs")
            cmd.add_argument("--linear-core", action="store_true", help="read the two model measurements recorded during replay")
            cmd.add_argument("--details", action="store_true", help="include coverage by contract and tool")
            cmd.add_argument("--dashboard", action="store_true", help="derive model and calibration points offline")
    reuse = commands.add_parser("reselect", help="replay changed bindings from recorded finalists only")
    reuse.add_argument("parent", type=Path)
    reuse.add_argument("--name", required=True)
    compare = commands.add_parser("compare", help="compare two verified L1 runs offline")
    compare.add_argument("native", type=Path)
    compare.add_argument("extended", type=Path)
    lookup = commands.add_parser("lookup")
    lookup.add_argument("table", type=Path)
    lookup.add_argument("key", nargs="?")
    args = parser.parse_args(argv)
    if args.command in ("run", "inspect", "probe"):
        if args.config == args.policy == Path("-"):
            raise ValueError("only one of --config and --policy can use stdin")
        config = read_config(args.config, search=args.search)
        if args.precision:
            config["precisions"] = [args.precision]
        if args.policy:
            config = policy.apply(config, policy.read_object(args.policy))
        if args.command == "probe":
            report = hardware.probe(config)
            result = dict(**report, plan=hardware.preview(config, report))
        else:
            result = pipeline.run(pipeline.register(config, args.name, inspect=args.command == "inspect",
                                                    functional=getattr(args, "functional", False),
                                                    diagnostic=getattr(args, "diagnostic", False)))
    elif args.command == "reselect":
        from .evaluation.reselect import register
        result = pipeline.run(register(args.parent.resolve(), args.name))
    elif args.command == "resume":
        result = pipeline.run(args.run.resolve(), resume=True)
    elif args.command == "verify":
        result = pipeline.verify(args.run.resolve(), details=args.details, points=args.dashboard,
                                 linear=args.linear_core)
        if args.execute:
            if result.get("mode"):
                raise ValueError("this run has no deployment table. Use verify without --execute.")
            result["execution"] = pipeline.execute_table(args.run.resolve())
            if "strict" in result:
                result["strict"]["execution"] = pipeline.execute_table(args.run.resolve(), strict=True)
    elif args.command == "compare":
        from .evaluation.points import compare
        result = compare(args.native.resolve(), args.extended.resolve())
    elif args.key:
        result = runtime.lookup(args.table, args.key)
    else:
        entries = json.loads(args.table.read_text())["entries"]
        result = {k: _summary(e) for k, e in entries.items()}
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result.get("mode") == "inspect":
        return 2 if result["missing"] or not result["groups"] else 0
    if result.get("mode") == "functional":
        return 2 if result["missing"] or result["failures"] or not result["validated"] else 0
    if args.command in ("run", "resume", "verify", "reselect") and (
            result["missing"] or result.get("incomplete") or result.get("strict", {}).get("missing")
            or result.get("strict", {}).get("incomplete") or not result["entries"]
            or result["entries"] != sum(result["decisions"].values())):
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as e:
        sys.exit(f"l1_autotune: {e}")
