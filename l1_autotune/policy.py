"""Agent input is data. It cannot change the workload, correctness or ranking."""
import json
from pathlib import Path
import sys

from .backends import NAMES

EXTENSIONS = ("schedule_extensions", "custom_find", "expand_configs")
EXPANSION_FLAGS = (*EXTENSIONS, "build_supplement")
PHASES = ("prefill", "decode")
FIXED_TIMING = ("profiler_warmup", "profiler_iterations", "profiler_sleep_ms", "profiler_workspace_count")


def precision_scope(templates):
    """Pick an experiment scope. Template visibility is not a correctness result."""
    from .contracts import ROUTES
    available = set(templates)
    floating = {"FP8", "NVFP4"} <= available
    selected = [p for p in ROUTES if p in available and not (floating and p.startswith("INT"))]
    return dict(source="cutlass_enumerate", templates=templates, selected=selected,
                excluded=[p for p in ROUTES if p not in selected],
                reason="prefer_fp8_nvfp4" if floating else "visible_templates")


def tool_options(options, phase=None, precision=None):
    """Resolve tool defaults, phase, precision, then precision-specific phase."""
    resolved = {}
    for scope in (options, options.get("by_precision", {}).get(precision, {})):
        resolved.update((k, v) for k, v in scope.items() if k not in (*PHASES, "phases", "by_precision"))
        resolved.update(scope.get(phase, {}))
    return resolved


def with_native(name, defaults, limit, selected):
    """Keep the workload's native axes. Only additions depend on the agent plan."""
    opts = dict(limit if selected is None else selected)
    if selected is None:
        opts.update({key: False for key in EXPANSION_FLAGS if key in opts})
    if name == "cutlass":
        extension_axes = {}
        for axis, values in defaults.items():
            if not isinstance(values, list):
                continue
            base = [n for n in limit[axis] if n in values]
            extra = [] if selected is None else selected[axis]
            opts[axis] = list(dict.fromkeys([*base, *extra]))
            if opts.get("build_supplement") and opts[axis] != extra:
                extension_axes[axis] = extra
        if extension_axes:
            opts["_extension_axes"] = extension_axes
    elif name == "cublaslt":
        opts["recommendations"] = limit["recommendations"]
    elif name == "triton":
        opts["pruning"] = limit["pruning"]
    if "fast_accum" in limit:
        opts["fast_accum"] = limit["fast_accum"]
    else:
        opts.pop("fast_accum", None)
    return opts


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


def _object(obj, label):
    if not isinstance(obj, dict):
        raise ValueError(f"{label} must be a JSON object")
    return obj


def read_object(path):
    raw = sys.stdin.read() if str(path) == "-" else Path(path).read_text()
    return _object(json.loads(raw), "input")


def _fields(obj, allowed, label):
    extra = _object(obj, label).keys() - allowed
    if extra:
        raise ValueError(f"invalid {label} options {sorted(extra)}")


def positive(value):
    return type(value) is int and value > 0


def series(values, valid):
    return (isinstance(values, list) and values and all(valid(x) for x in values)
            and len(values) == len(set(values)))


def names(values, allowed):
    return series(values, lambda value: isinstance(value, str) and value in allowed)


def _validate_scope(options, rules, name, extra=PHASES):
    _fields(options, (*rules, *extra), name)
    for key, value in options.items():
        if key in PHASES:
            _validate_scope(value, rules, f"{name}.{key}", ())
        elif key in rules and not rules[key](value):
            raise ValueError(f"invalid {name}.{key}")


def validate(tools, *, native=False):
    from .contracts import FAMILIES, ROUTES
    from .hardware import module
    _fields(tools, NAMES, "tools")
    if not tools:
        raise ValueError("choose one or more known tools")
    for name, options in tools.items():
        backend = module(name)
        rules = dict(
            backend.OPTIONS,
            timeout_s=positive,
            fast_accum=lambda v: v in ("both", "off"),
            families=lambda v: names(v, FAMILIES),
            precisions=lambda v: names(v, ROUTES),
        )
        _validate_scope(options, rules, name, (*PHASES, "phases", "by_precision"))
        if "phases" in options and not names(options["phases"], PHASES):
            raise ValueError(f"invalid {name}.phases")
        scopes = options.get("by_precision", {})
        _fields(scopes, ROUTES, f"{name}.by_precision")
        for p, scope in scopes.items():
            _validate_scope(scope, rules, f"{name}.by_precision.{p}")
        for _, _, resolved in variants(options):
            if native and any(resolved.get(k) for k in EXPANSION_FLAGS):
                raise ValueError(f"{name} expansion requires guided_extended search")
            if hasattr(backend, "validate_options"):
                backend.validate_options(resolved)


def _merge_scope(base, overrides, name):
    merged = {**base, **_object(overrides, name)}
    # A global override supersedes the same field in inherited phase defaults.
    for ph in merged.keys() & PHASES:
        prior = {k: v for k, v in base.get(ph, {}).items() if k not in overrides}
        local = _object(overrides.get(ph, {}), f"{name}.{ph}")
        merged[ph] = {**prior, **local}
        if not merged[ph]:
            del merged[ph]
    return merged


def select_tools(defaults, selected):
    """An explicit list restricts the backends, not their unspecified search axes."""
    _fields(selected, defaults, "tools")
    tools = {}
    for name, overrides in selected.items():
        base = defaults[name]
        tools[name] = merged = _merge_scope(base, overrides, name)
        if "by_precision" in overrides:
            scopes = _object(overrides["by_precision"], f"{name}.by_precision")
            previous = base.get("by_precision", {})
            merged["by_precision"] = dict(previous)
            for p, scope in scopes.items():
                merged["by_precision"][p] = _merge_scope(previous.get(p, {}), scope, f"{name}.by_precision.{p}")
    return tools


def apply(cfg, plan):
    """An agent can narrow the workload, but cannot grant new permissions."""
    from .hardware import module
    _fields(plan, ("tools", "budget", "reason"), "policy")
    if not plan:
        return dict(cfg)
    tools = cfg["tools"]
    if "tools" in plan:
        tools = select_tools(tools, plan["tools"])
        validate(tools)
    requested = plan.get("budget", {})
    _fields(requested, cfg["budget"], "budget")
    if any(not positive(v) or v > cfg["budget"][k] for k, v in requested.items()):
        raise ValueError("policy may only reduce the configured time budget")
    budget = {**cfg["budget"], **requested}
    for name, current in tools.items():
        base = cfg["tools"][name]
        limits = (*getattr(module(name), "LIMITS", ()), "timeout_s")
        if "phases" in base and not set(current.get("phases", PHASES)) <= set(base["phases"]):
            raise ValueError(f"policy exceeds {name}.phases")
        for precision, ph, cur_ph in variants(current):
            if cur_ph.get("timeout_s", 0) > budget["tool_timeout_s"]:
                raise ValueError(f"policy exceeds {name}.timeout_s")
            base_ph = tool_options(base, ph, precision)
            for field in FIXED_TIMING:
                if base_ph.get(field) != cur_ph.get(field):
                    raise ValueError(f"policy cannot change {name}.{field}")
            if base_ph.get("fast_accum") == "off" and cur_ph.get("fast_accum") != "off":
                raise ValueError(f"fast_accum disabled for {name}")
            for flag in EXPANSION_FLAGS:
                if cur_ph.get(flag) and not base_ph.get(flag, flag == "build_supplement"):
                    raise ValueError(f"{flag} disabled for this workload")
            for field, value in base_ph.items():
                if isinstance(value, list) and not set(cur_ph[field]) <= set(value):
                    raise ValueError(f"policy exceeds {name}.{field}")
            for field in limits:
                cap = base_ph.get(field)
                if type(cap) is int and (not positive(cur_ph[field]) or cur_ph[field] > cap):
                    raise ValueError(f"policy exceeds {name}.{field}")
    result = dict(cfg, tools=tools, budget=budget)
    if "reason" in plan:
        if not isinstance(plan["reason"], str) or not plan["reason"].strip():
            raise ValueError("expected a nonempty policy reason")
        result["agent_reason"] = plan["reason"]
    return result


def resolve(op, options, probe):
    """Resolve the worker's parameters and eligibility in one pass."""
    phase = op.get("phase")
    effective = tool_options(options, phase, op["precision"])
    if "phases" in options and phase not in options["phases"]:
        return effective, "excluded", "phase outside agent policy"
    for field, key in (("precision", "precisions"), ("family", "families")):
        scope = effective.pop(key, None)
        if scope and op[field] not in scope:
            return effective, "excluded", f"{field} outside agent policy"
    if not probe["available"]:
        return effective, "missing", probe.get("reason")
    if op["family"] not in probe["families"]:
        return effective, "unsupported", "no native template for this operator"
    supported = probe.get("matrix_precisions")
    if op["family"] == "matrix" and supported is not None and op["precision"] not in supported:
        return effective, "unsupported", probe.get("matrix_gap") or "no native template for this encoding"
    return effective, "eligible", None


def eligibility(op, options, probe):
    return resolve(op, options, probe)[1:]
