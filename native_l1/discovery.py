"""One isolated invocation of the native tool per distinct physical problem."""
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
from .contracts import blocks, digest, physical
from .records import append, rows, verified_registration
from .runtime import freeze


def discovery_key(op, backend):
    # Phase changes preconditioning, not the kernel (notably the last-token Head).
    return digest([backend, {k: v for k, v in op.items() if k != "phase"}])


def _worker(root, name):
    import torch
    registration = verified_registration(root)
    cfg = registration["config"]
    device = hardware.device()
    if device != registration["environment"]["device"]:
        raise RuntimeError("CUDA device changed")
    payload = torch.load(sys.stdin.buffer, weights_only=True, map_location="cpu")
    op, args = payload["op"], tuple(x.cuda() for x in payload["args"])
    key = discovery_key(op, name)

    def record(event, **details):
        append(root, event, backend=name, key=key, **details)

    options = dict(cfg["tools"][name], timeout_s=payload["timeout"])
    ctx = Context(root, device, options, record, registration["environment"]["tools"][name])
    offered = []
    reason = None
    try:
        for candidate in hardware.module(name).tune(op, args, ctx):
            if candidate.backend != name or candidate.source == "baseline":
                raise ValueError("a tool may only nominate its own non-baseline implementations")
            if name in ("cutlass", "cublaslt") and (
                    candidate.source != "upstream" or candidate.config.get("level") != "P0"):
                raise ValueError("extension results cannot enter official discovery")
            offered.append(freeze(candidate, root))
        status = "returned" if offered else "no_result"
    except Unsupported as e:
        status, reason = "unsupported", str(e)
    except Exception as e:
        traceback.print_exc()
        status, reason = "error", f"{type(e).__name__}: {e}"[:1600]
    record("discovery", status=status, reason=reason, implementations=offered,
           seconds=time.monotonic() - payload["start"])


def discover(root, op, args, name, registration, saved):
    import torch
    native = physical(op)
    key = discovery_key(native, name)
    if key in saved:
        return saved[key]
    first = (root / "results.jsonl").stat().st_size
    start = time.monotonic()
    budget = registration["config"]["budget"]
    available = registration["environment"]["tools"][name]
    remaining = budget["search_s"] - sum(row["seconds"] for row in saved.values())
    timeout = min(budget["tool_timeout_s"], int(remaining))

    def stop(status, reason):
        append(root, "discovery", backend=name, key=key, status=status, reason=reason,
               implementations=[], seconds=time.monotonic() - start)

    status, reason = policy.eligibility(op, registration["config"]["tools"][name], available)
    if status != "eligible":
        stop(status, reason)
    elif timeout <= 0:
        stop("budget_exhausted", "native discovery budget")
    else:
        # Workers share the runtime environment used by probe and static replay.
        # Transfer only this problem's inputs. No CUDA IPC or persistent copies.
        with tempfile.TemporaryFile(dir=root) as transfer:
            sample = tuple(t.detach().cpu() for t in next(blocks(native, args)))
            torch.save(dict(op=native, args=sample, timeout=timeout, start=start), transfer)
            transfer.seek(0)
            command = [sys.executable, "-B", "-m", __name__, str(root), name]
            source = str(Path(__file__).resolve().parents[1])
            paths = [source, os.getenv("PYTHONPATH")]
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, paths)),
                       TRITON_CACHE_DIR=str(root / "cache/triton"))
            # Native builders and RPC runners spawn children. A timeout must
            # release just this invocation's workers as well as its parent.
            with subprocess.Popen(command, stdin=transfer, env=env, cwd=root, start_new_session=True) as proc:
                try:
                    if proc.wait(timeout=timeout):
                        stop("error", f"tool process exit {proc.returncode}")
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    stop("timeout", f"native tool exceeded {timeout}s")
    saved[key] = next(r for r in rows(root, first) if r["event"] == "discovery" and r["key"] == key)
    return saved[key]


if __name__ == "__main__":
    _worker(Path(sys.argv[1]), sys.argv[2])
