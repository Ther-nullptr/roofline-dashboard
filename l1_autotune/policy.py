"""Agent input is data. It cannot change the workload, correctness or ranking."""
import json
from pathlib import Path
import sys

from .backends import NAMES

EXTENSIONS = ("schedule_extensions", "custom_find", "expand_configs")
PHASES = ("prefill", "decode")


def tool_options(options, phase=None):
    """Resolve effective flat options for one phase without mutating the stored config."""
    resolved = {k: v for k, v in options.items() if k not in (*PHASES, "phases")}
    if phase in PHASES and isinstance(options.get(phase), dict):
        resolved.update(options[phase])
    return resolved


def phase_specific(options):
    """True when prefill and decode resolve to different eligibility or search parameters."""
    if "phases" in options and set(options["phases"]) != set(PHASES):
        return True
    return tool_options(options, "prefill") != tool_options(options, "decode")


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
        phase_rules = dict(
            backend.OPTIONS,
            fast_accum=lambda v: v in ("both", "off"),
            families=lambda v: series(v, lambda f: isinstance(f, str) and f in families),
            precisions=lambda v: series(v, lambda p: isinstance(p, str) and p in ROUTES),
        )
        rules = dict(
            phase_rules,
            phases=lambda v: series(v, lambda ph: isinstance(ph, str) and ph in PHASES),
            **{ph: lambda v: isinstance(v, dict) for ph in PHASES},
        )
        _fields(options, rules, name)
        for key, value in options.items():
            if not rules[key](value):
                raise ValueError(f"invalid {name}.{key}")
            if key in PHASES:
                _fields(value, phase_rules, f"{name}.{key}")
                for subkey, subval in value.items():
                    if not phase_rules[subkey](subval):
                        raise ValueError(f"invalid {name}.{key}.{subkey}")
        if hasattr(backend, "validate_options"):
            for ph in options.get("phases", PHASES):
                backend.validate_options(tool_options(options, ph))


def _merge_tool(base, overrides, name):
    if not isinstance(overrides, dict):
        raise ValueError(f"{name} must be a JSON object")
    merged = {k: (dict(v) if k in PHASES and isinstance(v, dict) else v) for k, v in base.items()}
    for key, value in overrides.items():
        if key in PHASES:
            if not isinstance(value, dict):
                raise ValueError(f"{name}.{key} must be a JSON object")
            continue
        merged[key] = value
        if key != "phases":
            for ph in PHASES:
                if ph in merged and isinstance(merged[ph], dict):
                    merged[ph].pop(key, None)
    for ph in PHASES:
        if ph in overrides:
            merged[ph] = {**merged.get(ph, {}), **overrides[ph]}
        if ph in merged and not merged[ph]:
            merged.pop(ph)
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
    for name, current in tools.items():
        base = cfg["tools"][name]
        if "phases" in base and not set(current.get("phases", PHASES)) <= set(base["phases"]):
            raise ValueError(f"policy exceeds {name}.phases")
        for ph in current.get("phases", PHASES):
            cur_ph = tool_options(current, ph)
            base_ph = tool_options(base, ph)
            if base_ph.get("fast_accum") == "off" and cur_ph.get("fast_accum") != "off":
                raise ValueError(f"fast_accum disabled for {name}")
            for flag in (*EXTENSIONS, "build_supplement"):
                if cur_ph.get(flag) and not base_ph.get(flag, flag == "build_supplement"):
                    raise ValueError(f"{flag} disabled for this workload")
            for field, value in base_ph.items():
                if isinstance(value, list) and not set(cur_ph[field]) <= set(value):
                    raise ValueError(f"policy exceeds {name}.{field}")
            for field in getattr(module(name), "LIMITS", ()):
                if type(base_ph.get(field)) is int:
                    n = cur_ph[field]
                    if type(n) is not int or n > base_ph[field]:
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
    phase = op.get("phase")
    if "phases" in options and phase not in options["phases"]:
        return "excluded", "phase outside agent policy"
    effective = tool_options(options, phase)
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
