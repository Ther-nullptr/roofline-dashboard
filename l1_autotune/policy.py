"""Agent input is data. It cannot change the workload, correctness or ranking."""
import json
from pathlib import Path
import sys

from .backends import NAMES

EXTENSIONS = ("schedule_extensions", "custom_find", "expand_configs")
PHASES = ("prefill", "decode")
FIXED_TIMING = ("profiler_warmup", "profiler_iterations", "profiler_sleep_ms", "profiler_workspace_count")


def tool_options(options, phase=None, precision=None):
    """Resolve tool defaults, phase, precision, then precision-specific phase."""
    resolved = {}
    for scope in (options, options.get("by_precision", {}).get(precision, {})):
        resolved.update((k, v) for k, v in scope.items() if k not in (*PHASES, "phases", "by_precision"))
        resolved.update(scope.get(phase, {}))
    return resolved


def variants(options):
    """Yield the default and each explicit precision's effective phase settings."""
    for precision in (None, *options.get("by_precision", {})):
        for phase in options.get("phases", PHASES):
            yield precision, phase, tool_options(options, phase, precision)


def phase_specific(options, precision=None):
    """True when prefill and decode resolve to different eligibility or search parameters."""
    if "phases" in options and set(options["phases"]) != set(PHASES):
        return True
    return tool_options(options, "prefill", precision) != tool_options(options, "decode", precision)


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


def _validate_scope(options, rules, name, *, top=False):
    extra = ("phases", "by_precision") if top else ()
    _fields(options, (*rules, *PHASES, *extra), name)
    for key, value in options.items():
        if key in extra:
            continue
        if key in PHASES:
            _fields(value, rules, f"{name}.{key}")
            for field, item in value.items():
                if not rules[field](item):
                    raise ValueError(f"invalid {name}.{key}.{field}")
        elif not rules[key](value):
            raise ValueError(f"invalid {name}.{key}")


def validate(tools):
    from .contracts import ROUTES
    from .hardware import module
    families = {"matrix", *(step for _, _, steps in ROUTES.values() for step in steps)}
    _fields(tools, NAMES, "tools")
    if not tools:
        raise ValueError("choose one or more known tools")
    for name, options in tools.items():
        backend = module(name)
        rules = dict(
            backend.OPTIONS,
            timeout_s=positive,
            fast_accum=lambda v: v in ("both", "off"),
            families=lambda v: series(v, lambda f: isinstance(f, str) and f in families),
            precisions=lambda v: series(v, lambda p: isinstance(p, str) and p in ROUTES),
        )
        _validate_scope(options, rules, name, top=True)
        if "phases" in options and not series(options["phases"], lambda ph: ph in PHASES):
            raise ValueError(f"invalid {name}.phases")
        scopes = options.get("by_precision", {})
        _fields(scopes, ROUTES, f"{name}.by_precision")
        for p, scope in scopes.items():
            _validate_scope(scope, rules, f"{name}.by_precision.{p}")
        if hasattr(backend, "validate_options"):
            for _, _, resolved in variants(options):
                backend.validate_options(resolved)


def _merge_scope(base, overrides, name):
    if not isinstance(overrides, dict):
        raise ValueError(f"{name} must be a JSON object")
    merged = {**base, **overrides}
    for ph in PHASES:
        if not isinstance(overrides.get(ph, {}), dict):
            raise ValueError(f"{name}.{ph} must be a JSON object")
        prior = {k: v for k, v in base.get(ph, {}).items() if k not in overrides}
        merged[ph] = {**prior, **overrides.get(ph, {})}
        if not merged[ph]:
            del merged[ph]
    return merged


def _merge_tool(base, overrides, name):
    merged = _merge_scope(base, overrides, name)
    existing = base.get("by_precision", {})
    scopes = overrides.get("by_precision", {})
    if not isinstance(scopes, dict):
        raise ValueError(f"{name}.by_precision must be a JSON object")
    if existing or scopes:
        merged["by_precision"] = {
            p: _merge_scope(existing.get(p, {}), scopes.get(p, {}), f"{name}.by_precision.{p}")
            for p in sorted(existing.keys() | scopes.keys())
        }
    return merged


def select_tools(defaults, selected):
    """An explicit list restricts the backends, not their unspecified search axes."""
    _fields(selected, defaults, "tools")
    return {name: _merge_tool(defaults[name], overrides, name) for name, overrides in selected.items()}


def apply(cfg, plan):
    """An agent can narrow the workload, but cannot grant new permissions."""
    from .hardware import module
    _fields(plan, ("tools", "budget", "reason"), "policy")
    tools = select_tools(cfg["tools"], plan.get("tools", cfg["tools"]))
    validate(tools)
    limits = plan.get("budget", {})
    _fields(limits, cfg["budget"], "budget")
    if any(not positive(v) or v > cfg["budget"][k] for k, v in limits.items()):
        raise ValueError("policy may only reduce the configured time budget")
    budget = {**cfg["budget"], **limits}
    for name, current in tools.items():
        base = cfg["tools"][name]
        if "phases" in base and not set(current.get("phases", PHASES)) <= set(base["phases"]):
            raise ValueError(f"policy exceeds {name}.phases")
        for precision, ph, cur_ph in variants(current):
            base_ph = tool_options(base, ph, precision)
            for field in FIXED_TIMING:
                if base_ph.get(field) != cur_ph.get(field):
                    raise ValueError(f"policy cannot change {name}.{field}")
            if cur_ph.get("timeout_s", 0) > budget["tool_timeout_s"]:
                raise ValueError(f"policy exceeds {name}.timeout_s")
            if base_ph.get("fast_accum") == "off" and cur_ph.get("fast_accum") != "off":
                raise ValueError(f"fast_accum disabled for {name}")
            for flag in (*EXTENSIONS, "build_supplement"):
                if cur_ph.get(flag) and not base_ph.get(flag, flag == "build_supplement"):
                    raise ValueError(f"{flag} disabled for this workload")
            for field, value in base_ph.items():
                if isinstance(value, list) and not set(cur_ph[field]) <= set(value):
                    raise ValueError(f"policy exceeds {name}.{field}")
            for field in (*getattr(module(name), "LIMITS", ()), "timeout_s"):
                if type(base_ph.get(field)) is int:
                    n = cur_ph[field]
                    if type(n) is not int or n > base_ph[field]:
                        raise ValueError(f"policy exceeds {name}.{field}")
    result = dict(cfg, tools=tools, budget=budget)
    if "reason" in plan:
        if not isinstance(plan["reason"], str) or not plan["reason"].strip():
            raise ValueError("expected a nonempty policy reason")
        result["agent_reason"] = plan["reason"]
    return result


def eligibility(op, options, probe):
    """One decision for inspection, functional checks and timed discovery."""
    phase = op.get("phase")
    if "phases" in options and phase not in options["phases"]:
        return "excluded", "phase outside agent policy"
    effective = tool_options(options, phase, op["precision"])
    for field in ("precision", "family"):
        scope = effective.get("precisions" if field == "precision" else "families")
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
