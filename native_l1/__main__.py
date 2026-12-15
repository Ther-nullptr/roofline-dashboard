"""python3 -B -m native_l1 run --config native_l1/configs/llama3.json"""
import argparse
import json
from pathlib import Path
import sys

from . import hardware, pipeline, policy, runtime
from .contracts import DEFAULT, ROUTES, read_config


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python3 -B -m native_l1")
    commands = parser.add_subparsers(required=True, dest="command")
    for action in ("probe", "inspect", "run"):
        cmd = commands.add_parser(action)
        cmd.add_argument("--config", type=Path, default=DEFAULT, help="workload JSON file or - for stdin")
        cmd.add_argument("--policy", type=Path, help="agent search plan JSON file or - for stdin")
        cmd.add_argument("--precision", choices=ROUTES, help="run just this precision")
        if action != "probe":
            cmd.add_argument("--name", help="new directory name under runs/")
        if action == "run":
            cmd.add_argument("--functional", action="store_true",
                             help="smoke only: load and check native results in a fresh process, without ranking or a table")
    for action in ("resume", "verify"):
        cmd = commands.add_parser(action)
        cmd.add_argument("run", type=Path)
        if action == "verify":
            cmd.add_argument("--execute", action="store_true", help="also execute the table on real CUDA inputs")
            cmd.add_argument("--details", action="store_true", help="include coverage by contract and tool")
    lookup = commands.add_parser("lookup")
    lookup.add_argument("table", type=Path)
    lookup.add_argument("key", nargs="?")
    args = parser.parse_args(argv)
    if args.command in ("run", "inspect", "probe"):
        if args.config == args.policy == Path("-"):
            raise ValueError("only one of --config and --policy can use stdin")
        config = read_config(args.config)
        if args.precision:
            config["precisions"] = [args.precision]
        if args.policy:
            config = policy.apply(config, policy.read_object(args.policy))
        if args.command == "probe":
            report = hardware.probe(config)
            result = dict(**report, plan=hardware.preview(config, report))
        else:
            result = pipeline.run(pipeline.register(config, args.name, inspect=args.command == "inspect",
                                                    functional=getattr(args, "functional", False)))
    elif args.command == "resume":
        result = pipeline.run(args.run.resolve(), resume=True)
    elif args.command == "verify":
        result = pipeline.verify(args.run.resolve(), details=args.details)
        if args.execute:
            if result.get("mode") in ("inspect", "functional"):
                raise ValueError("this run has no deployment table. Use verify without --execute.")
            result["execution"] = pipeline.execute_table(args.run.resolve())
    elif args.key:
        result = runtime.lookup(args.table, args.key)
    else:
        entries = json.loads(args.table.read_text())["entries"]
        result = {k: {**{field: e["contract"][field] for field in ("precision", "phase", "family", "m", "n", "k")},
                      "backend": e["implementation"]["backend"], "source": e["implementation"]["source"],
                      "level": e["implementation"]["config"].get("level"), "status": e["status"]}
                  for k, e in entries.items()}
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result.get("mode") == "inspect":
        return 2 if result["missing"] or not result["groups"] else 0
    if result.get("mode") == "functional":
        return 2 if result["missing"] or result["failures"] or not result["validated"] else 0
    if args.command in ("run", "resume", "verify") and (
            result["missing"] or not result["entries"] or result["decisions"].get("unverified")):
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as e:
        sys.exit(f"native_l1: {e}")
