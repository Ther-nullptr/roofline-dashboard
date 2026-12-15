"""Agent input is data. It cannot change the workload, correctness or ranking."""
import json
from pathlib import Path
import sys

from .backends import NAMES


def read_object(path):
    data = json.loads(sys.stdin.read() if str(path) == "-" else Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    return data


def _fields(obj, allowed, label):
    if not isinstance(obj, dict):
        raise ValueError(f"{label} must be a JSON object")
    extra = set(obj) - set(allowed)
    if extra:
        raise ValueError(f"invalid {label} options {sorted(extra)}, allowed fields are {sorted(allowed)}")


def positive(value):
    return type(value) is int and value > 0


def series(values, valid):
    return (isinstance(values, list) and values and all(valid(x) for x in values)
            and len(values) == len(set(values)))


def validate(tools):
    from .contracts import ROUTES
    from .hardware import module
    families = {"matrix", *(step for _, _, steps in ROUTES.values() for step in steps)}
    _fields(tools, NAMES, "tools")
    if not tools:
        raise ValueError("choose one or more known tools")
    for name, options in tools.items():
        backend = module(name)
        rules = dict(backend.OPTIONS,
                     families=lambda v: series(v, lambda f: isinstance(f, str) and f in families),
                     precisions=lambda v: series(v, lambda p: isinstance(p, str) and p in ROUTES))
        _fields(options, rules, name)
        for key, value in options.items():
            if not rules[key](value):
                raise ValueError(f"invalid {name}.{key}")
        if hasattr(backend, "validate_options"):
            backend.validate_options(options)


def apply(cfg, plan):
    """A tools map selects backends. Preserve explicit scope and resource limits."""
    from .hardware import module
    _fields(plan, ("tools", "budget", "reason"), "policy")
    selected = plan.get("tools", cfg["tools"])
    validate(selected)
    _fields(selected, cfg["tools"], "configured tools")
    tools = {}
    for name, options in selected.items():
        base = cfg["tools"][name]
        tools[name] = current = dict(options)
        for scope in ("families", "precisions"):
            if scope in base and not set(current.setdefault(scope, base[scope])) <= set(base[scope]):
                raise ValueError(f"policy exceeds {name}.{scope}")
        for field in getattr(module(name), "LIMITS", ()):
            if field in base and type(base[field]) is int:
                n = current.setdefault(field, base[field])
                if type(n) is not int or n > base[field]:
                    raise ValueError(f"policy exceeds {name}.{field}")
    limits = plan.get("budget", {})
    _fields(limits, cfg["budget"], "budget")
    if any(not positive(v) or v > cfg["budget"][k] for k, v in limits.items()):
        raise ValueError("policy may only reduce the configured time budget")
    result = dict(cfg, tools=tools, budget={**cfg["budget"], **limits})
    if "reason" in plan:
        if not isinstance(plan["reason"], str) or not plan["reason"].strip():
            raise ValueError("expected a nonempty policy reason")
        result["agent_reason"] = plan["reason"]
    return result


def eligibility(op, options, probe):
    """One decision for inspection, functional checks and timed discovery."""
    for field in ("precision", "family"):
        scope = options.get("precisions" if field == "precision" else "families")
        if scope and op[field] not in scope:
            return "excluded", f"{field} outside agent policy"
    if not probe["available"]:
        return "missing", probe.get("reason")
    if op["family"] not in probe["families"]:
        return "unsupported", "no native template for this operator"
    supported = probe.get("matrix_precisions")
    if op["family"] == "matrix" and supported is not None and op["precision"] not in supported:
        return "unsupported", probe.get("matrix_gap") or "no native template for this encoding"
    return "eligible", None
