"""Query facts on the visible CUDA device. Tool-specific support is probed separately."""
import ctypes as C
import importlib
import platform
import subprocess


def driver():
    return C.CDLL("libcuda.so.1")


def target(attributes):
    return f"sm_{attributes['cc']}"


def compile_target(attributes, compiler):
    """Ask the installed compiler whether it supports this device's accelerated ISA."""
    generic = target(attributes)
    if compiler:
        accelerated = generic + "a"
        result = subprocess.run([compiler, "-arch=" + accelerated, "--dryrun", "-x", "cu", "-c", "-"],
                                input="", text=True, capture_output=True)
        if result.returncode == 0:
            return accelerated
    return generic


def device():
    import torch
    if not torch.cuda.is_available() or not torch.version.cuda:
        raise RuntimeError("CUDA unavailable")
    current = torch.cuda.current_device()
    prop = torch.cuda.get_device_properties(current)
    lib = driver()

    def query(function, *args):
        result = C.c_int()
        rc = function(C.byref(result), *args)
        if rc:
            raise RuntimeError(f"{function.__name__} failed: {rc}")
        return result.value

    info = {name: query(lib.cuDeviceGetAttribute, attribute, current) for name, attribute in
            dict(threads=1, smem_static=8, warp=10, registers=12, sms=16, l2=38,
                 registers_per_sm=82, smem_optin=97).items()}
    uuid = (C.c_ubyte * 16)()
    if lib.cuDeviceGetUuid(C.byref(uuid), current):
        raise RuntimeError("CUDA UUID unavailable")
    info.update(name=prop.name, uuid=bytes(uuid).hex(), cc=10 * prop.major + prop.minor,
                memory=prop.total_memory, torch=str(torch.__version__), cuda=torch.version.cuda,
                driver=query(lib.cuDriverGetVersion), host=platform.machine())
    info["target"] = target(info)
    return info


def module(name):
    from .backends import NAMES
    if name not in NAMES:
        raise ValueError(f"unknown tuning backend {name}")
    return importlib.import_module(f".backends.{name}", __package__)


def probe(cfg):
    try:
        facts = device()
    except (ImportError, OSError, RuntimeError) as e:
        facts = None
        reason = str(e)
    tools = {}
    for name, options in cfg["tools"].items():
        try:
            tools[name] = module(name).probe(facts, options)
        except Exception as e:
            tools[name] = dict(available=False, reason=f"{type(e).__name__}: {e}")
    report = dict(device=facts, tools=tools)
    if cfg.get("auto_precisions"):
        from .policy import precision_scope
        catalog = tools.get("cutlass", {})
        templates = []
        if facts and catalog.get("installed"):
            templates = module("cutlass").template_precisions(catalog)
        report["precision_scope"] = precision_scope(templates)
    if not facts:
        report["reason"] = reason
    from .backends.host import nvcc_path
    compiler = nvcc_path()
    if compiler:
        report["nvcc"] = subprocess.run([compiler, "--version"], text=True,
                                        capture_output=True, timeout=15).stdout.strip()
    return report


def preview(cfg, report):
    from .contracts import ROUTES, workspace_bytes
    from .models.original import requirements
    from .policy import resolve, PHASES
    if "precision_scope" in report:
        cfg = dict(cfg, precisions=report["precision_scope"]["selected"])
    scope = cfg.get("families")
    matrix = {}
    for name, tool in report["tools"].items():
        opts = cfg["tools"][name]
        routes = {}
        for p in cfg["precisions"]:
            for phase in PHASES:
                op = dict(family="matrix", precision=p, phase=phase)
                resolved, status, reason = resolve(op, opts, tool)
                routes[f"{p}.{phase}"] = dict(status=status, reason=reason,
                    timeout_s=min(cfg["budget"]["tool_timeout_s"], resolved.get("timeout_s", float("inf"))))
        matrix[name] = dict(version=tool.get("version"), headers=tool.get("headers"), routes=routes)
    return dict(search=cfg.get("search", "native"), device=report["device"], load=cfg["load"], requested=cfg["precisions"],
                matrix=matrix,
                allow_fp8_fast_accum=cfg.get("allow_fp8_fast_accum", False),
                projections=dict.fromkeys(cfg["precisions"], "split"),
                families={p: [f for f in ("matrix", *ROUTES[p][2]) if not scope or f in scope]
                          for p in cfg["precisions"]},
                installed=[t for t, v in report["tools"].items() if v.get("installed", v["available"])],
                forward={p: dict(requirements(p), capture_alternative="decoded_mm" if p != "BF16" else None)
                         for p in cfg["precisions"]},
                tools=cfg["tools"], budget=cfg["budget"],
                limit_per_family_phase=cfg["limit_per_family_phase"],
                workspace=workspace_bytes(cfg, (report["device"] or {}).get("memory")),
                note="Per-contract availability requires real model inputs. No GPU task was submitted.")
