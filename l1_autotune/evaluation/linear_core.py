"""Time a frozen prepacked matrix path inside the model, without invoking search."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

from ..contracts import binding_key, digest, encode, file_hash, role_for
from ..models import llama, quantization
from ..records import index, verified_registration
from ..runtime import Table, check_inputs
from .numerics import Reference, sample_seed
from .timing import capture


def matrix_sequence(groups, entries):
    sequence = {}
    for key, group in groups.items():
        if group["contract"]["family"] != "matrix":
            continue
        if key not in entries or entries[key]["implementation"]["backend"] == "model":
            raise ValueError(f"missing tool binding for matrix {key}")
        for site, step in group["calls"]:
            sequence[site, step] = key
    if not sequence:
        raise ValueError("no recorded matrix calls")
    return sequence


def measure(root, precision, stage):
    import torch
    from transformers.cache_utils import DynamicCache

    reg = verified_registration(root)
    cfg = reg["config"]
    policy = cfg["measurement"]
    stored = index(root)["capture"][precision]
    path = root / "lookup.json"
    table = Table(path)
    sequence = matrix_sequence(stored["groups"], table.entries)
    ids, starts = llama.tokens(cfg)
    if starts != stored["request"]["starts"] or digest(ids.tolist()) != stored["request"]["tokens"]:
        raise ValueError("token window changed")
    steps = stored["request"]["steps"]
    length = cfg["load"]["prefill"]
    graphs, activations, observed, events = {}, {}, {}, {}
    checks = []
    work, traffic = Counter(), Counter()
    calls = [Counter() for _ in range(steps)]
    pool = torch.cuda.graph_pool_handle()

    def project(op, args, site, step):
        if op["family"] != "matrix":
            # Activation preparation is outside the prepacked matrix interval.
            return quantization.bind_step(op, op["m"])(*args)
        key = binding_key(op, role_for(op, site))
        if sequence.get((site, step)) != key or (site, step) in observed:
            raise ValueError(f"unexpected projection {site}/{step}")
        observed[site, step] = key
        check_inputs(op, args)
        if key not in activations:
            activations[key] = tuple(torch.empty_like(x) for x in args[::2])
        for buf, x in zip(activations[key], args[::2]):
            buf.copy_(x)
        token = (site, key)
        if token not in graphs:
            fixed = tuple(t for pair in zip(activations[key], args[1::2]) for t in pair)
            check_inputs(op, fixed)
            graphs[token] = capture(table.bind(op, site), fixed, Reference(op, args, policy),
                                    policy["warmup"], pool=pool)
        run = graphs[token]
        _, fixed, out = run.resources
        if any(x.data_ptr() != y.data_ptr() for x, y in zip(fixed[1::2], args[1::2])):
            raise ValueError("packed weight changed")
        if checking:
            events[site, step] = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            run()
            checks.append(Reference(op, args, policy, seed=sample_seed(stage, site, step)).output(out))
            work[step] += 2 * op["m"] * op["n"] * op["k"]
            traffic[step] += sum(x.numel() * x.element_size() for x in (*args, out))
            calls[step][table.entries[key]["implementation"]["backend"]] += 1
        else:
            start, stop = events[site, step]
            start.record()
            run()
            stop.record()
        # Later graphs reuse the capture pool. The model still needs this value.
        return out.clone()

    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        session = llama.Session(cfg, precision, project)
        gpu = ids.cuda()
        sweep = torch.zeros(2 * reg["environment"]["device"]["l2"], dtype=torch.uint8, device="cuda")

        def forward():
            observed.clear()
            session.step, session.cache = 0, DynamicCache()
            logits = [session.forward(gpu[:, :length])]
            for i in range(length, gpu.shape[1]):
                sweep.add_(1)
                logits.append(session.forward(gpu[:, i:i+1]))
            torch.cuda.synchronize()
            if observed != sequence or session.cache.get_seq_length() != stored["request"]["kv_length"]:
                raise ValueError("matrix calls or KV length changed")
            return torch.cat(logits, dim=1).argmax(dim=-1).cpu().tolist()

        checking = True
        tokens = forward()
        checking = False
        samples = [[] for _ in range(steps)]
        for r in range(policy["warmup"] + policy[stage]):
            if forward() != tokens:
                raise ValueError("model output tokens changed")
            if r < policy["warmup"]:
                continue
            totals = [0.] * steps
            for (_, step), (start, stop) in events.items():
                ms = start.elapsed_time(stop)
                if not 0 < ms < float("inf"):
                    raise ValueError("invalid event interval")
                totals[step] += ms
            for step, ms in enumerate(totals):
                samples[step].append(ms)
        return dict(table=file_hash(path), tokens=tokens, checked=len(checks), calls=calls,
                    max_l2=max(x["relative_l2"] for x in checks), max_peak=max(x["peak"] for x in checks),
                    steps=[dict(step=s, phase="decode" if s else "prefill", ops=work[s],
                                operand_bytes=traffic[s], samples_ms=times,
                                throughput=work[s] / median(times) / 1e9)
                           for s, times in enumerate(samples)])


def verify(root):
    reg = verified_registration(root)
    if reg.get("schema", 1) < 5 or llama.assets(reg["config"]) != reg["assets"]:
        raise ValueError("Linear Core requires a role-bound table and its registered model assets")
    report = {}
    for p in reg["config"]["precisions"]:
        pair = report[p] = {}
        for stage in ("formal", "replay"):
            cmd = [sys.executable, "-B", "-m", f"{__package__}.linear_core", str(root), p, stage]
            result = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
            if result.returncode:
                raise RuntimeError(f"{p} Linear Core {stage} failed, exit {result.returncode}")
            pair[stage] = json.loads(result.stdout.splitlines()[-1])
        if any(pair["formal"][k] != pair["replay"][k] for k in ("table", "tokens", "calls", "checked")):
            raise ValueError(f"{p} Linear Core replay mismatch")
    return report


if __name__ == "__main__":
    print(encode(measure(Path(sys.argv[1]), sys.argv[2], sys.argv[3])))
