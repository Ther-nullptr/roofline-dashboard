"""Discover each physical problem once. Isolate native compilers and profilers."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import traceback

from . import hardware, policy
from .backends import Context, Unsupported
from .contracts import blocks, digest, encode, physical
from .records import append, rows, verified_registration
from .runtime import freeze, identity


def discovery_key(op, backend, options=None):
    # Phase changes preconditioning, not the kernel (notably the last-token Head),
    # unless prefill and decode configure different search options for this tool.
    body = {k: v for k, v in op.items() if k != "phase"}
    precision = op.get("precision")
    if options is not None and policy.phase_specific(options, precision):
        return digest([backend, body, op["phase"], policy.tool_options(options, op["phase"], precision)])
    return digest([backend, body])


def _worker(root, name):
    import torch
    registration = verified_registration(root)
    device = hardware.device()
    if device != registration["environment"]["device"]:
        raise RuntimeError("CUDA device changed")
    payload = torch.load(sys.stdin.buffer, weights_only=True, map_location="cpu")
    op, args = payload["op"], tuple(x.cuda() for x in payload["args"])
    _invoke(root, name, registration, op, args, payload["timeout"], payload["start"], payload["progress"],
            batch=payload.get("batch"))


def _results(exports):
    # Keep timing out of descriptors and preserve native order for untimed tools.
    implementations, timings = [], {}
    for data, ms in exports:
        implementations.append(data)
        if ms is not None:
            timings[identity(data)] = ms
    if timings:
        implementations.sort(key=lambda data: timings.get(identity(data), float("inf")))
    return dict(implementations=implementations, profiler_ms=timings)


def _invoke(root, name, registration, op, args, timeout, start, progress=None, *, batch=None):
    cfg = registration["config"]
    device = registration["environment"]["device"]
    if batch is None:
        raw_options = cfg["tools"][name]
        key = discovery_key(op, name, raw_options)
        resolved = policy.tool_options(raw_options, op.get("phase"), op.get("precision"))
        extra = {}
    else:
        key, resolved, extra = batch

    def record(event, **details):
        append(root, event, backend=name, key=key, **details)

    options = dict(resolved, **extra, timeout_s=timeout)
    probed = registration["environment"]["tools"][name]
    if name == "cutlass" and registration.get("cutlass_build") and resolved.get("build_supplement", True):
        probed = dict(probed, supplement=registration["cutlass_build"])

    def checked(candidate):
        if candidate.backend != name or candidate.source == "baseline":
            raise ValueError("a tool may only nominate its own non-baseline implementations")
        if name in ("cutlass", "cutlass_evt", "cublaslt", "triton"):
            from .backends import check_route
            check_route(op, name, candidate.source, candidate.config, options)
        return freeze(candidate, root)

    if resolved.get("fast_accum") == "off":
        op = dict(op)
        op.pop("allow_fp8_fast_accum", None)
    if name == "cublaslt":
        options["deadline"] = start + timeout
    ctx = Context(root, device, options, record, probed)
    offered = []
    reason = None
    try:
        for candidate in hardware.module(name).tune(op, args, ctx):
            pair = (checked(candidate), candidate.profiler_ms)
            if progress is not None:
                os.write(progress, (encode(pair) + "\n").encode())
            offered.append(pair)
        status = "returned" if offered else "no_result"
    except TimeoutError as e:
        status, reason = "timeout", str(e)
    except Unsupported as e:
        status, reason = "unsupported", str(e)
    except Exception as e:
        traceback.print_exc()
        status, reason = "error", f"{type(e).__name__}: {e}"[:1600]
    record("discovery", status=status, reason=reason, **_results(offered),
           seconds=time.monotonic() - start)


def remaining_budget(registration, saved):
    total = registration["config"]["budget"]["search_s"]
    return total - registration.get("qualification_s", 0) - sum(row["seconds"] for row in saved.values())


def discover(root, op, args, name, registration, saved, *, batch=None):
    import torch
    raw_options = batch[1] if batch else registration["config"]["tools"][name]
    native = physical(op, name)
    key = batch[0] if batch else discovery_key(native, name, raw_options)
    if key in saved:
        return saved[key]
    first = (root / "results.jsonl").stat().st_size
    start = time.monotonic()
    budget = registration["config"]["budget"]
    available = registration["environment"]["tools"][name]
    remaining = remaining_budget(registration, saved) - registration.get("guided", {}).get("reserve_s", 0)
    opts = policy.tool_options(raw_options, op.get("phase"), op["precision"])
    timeout = min(budget["tool_timeout_s"], opts.get("timeout_s", budget["tool_timeout_s"]), int(remaining))

    def stop(status, reason, exports=()):
        append(root, "discovery", backend=name, key=key, status=status, reason=reason,
               **_results(exports), seconds=time.monotonic() - start)

    status, reason = policy.eligibility(op, raw_options, available)
    if status != "eligible":
        stop(status, reason)
    elif timeout <= 0:
        stop("budget_exhausted", "native discovery budget")
    elif name == "cublaslt":
        _invoke(root, name, registration, native, next(blocks(native, args)), timeout, start, batch=batch)
    else:
        # Workers share the runtime environment used by probe and static replay.
        # Transfer only this problem's inputs. No CUDA IPC or persistent copies.
        with tempfile.TemporaryFile(dir=root) as transfer, tempfile.TemporaryFile(dir=root) as progress:
            sample = tuple(t.detach().cpu() for t in next(blocks(native, args)))
            torch.save(dict(op=native, args=sample, timeout=timeout, start=start, progress=progress.fileno(),
                            batch=batch), transfer)
            transfer.seek(0)
            command = [sys.executable, "-B", "-m", __name__, str(root), name]
            source = str(Path(__file__).resolve().parents[1])
            paths = [source, os.getenv("PYTHONPATH")]
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, paths)),
                       TRITON_CACHE_DIR=str(root / "cache/triton"))
            # Native builders and RPC runners spawn children. A timeout must
            # release just this invocation's workers as well as its parent.
            with subprocess.Popen(command, stdin=transfer, env=env, cwd=root, start_new_session=True,
                                  pass_fds=(progress.fileno(),)) as proc:
                try:
                    rc = proc.wait(timeout=timeout)
                    status, reason = "error", f"tool process exit {rc}"
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    rc = proc.wait()
                    status, reason = "timeout", f"native tool exceeded {timeout}s"
            if rc and not any(r["event"] == "discovery" for r in rows(root, first)):
                progress.seek(0)
                stop(status, reason, (json.loads(line) for line in progress if line.endswith(b"\n")))
    saved[key] = next(r for r in rows(root, first) if r["event"] == "discovery" and r["key"] == key)
    return saved[key]


if __name__ == "__main__":
    _worker(Path(sys.argv[1]), sys.argv[2])
