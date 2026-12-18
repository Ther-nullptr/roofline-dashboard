"""Two projection-level Graph boundaries, replaying an already bound model."""
from collections import Counter, defaultdict
import math

from ..models.quantization import linear


def matrix_sequence(groups, entries):
    sequence = {}
    for key, group in groups.items():
        op = group["contract"]
        if op["family"] != "matrix" or op.get("calibration"):
            continue
        if key not in entries or entries[key]["implementation"]["backend"] == "model":
            raise ValueError(f"missing tool binding for matrix {key}")
        for site, step in group["calls"]:
            sequence[site, step] = key
    if not sequence:
        raise ValueError("no recorded matrix calls")
    return sequence


def traffic(op):
    """Logical bytes at the raw operator boundary, including packed K16 scales."""
    widths = {"bfloat16": 2, "int32": 4, "float32": 4}
    return sum(math.prod(t["shape"]) * widths.get(t["dtype"], 1) for t in (*op["inputs"], op["output"]))


def measure(session, table, registration, stored, *, full):
    import torch
    from transformers.cache_utils import DynamicCache

    model, (ids, _) = session["model"], session["window"]
    cfg = registration["config"]
    policy, length = cfg["measurement"], cfg["load"]["prefill"]
    sequence = matrix_sequence(stored["groups"], table.entries)
    gpu = ids.cuda()
    steps = stored["request"]["steps"]
    pool = torch.cuda.graph_pool_handle()
    sweep = torch.zeros(2 * table.ctx.device["l2"], dtype=torch.uint8, device="cuda")
    graphs, buffers, events = {}, {}, {}
    observed = []
    warm = True

    def run(site, step, inputs, compute):
        key = sequence[site, step]
        observed.append((site, step))
        if key not in buffers:
            buffers[key] = tuple(torch.empty_like(x) for x in inputs)
        fixed = buffers[key]
        for dst, x in zip(fixed, inputs):
            dst.copy_(x)
        token = (site, key)
        if token not in graphs:
            compute(*fixed)
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool=pool)
            try:
                out = compute(*fixed)
            finally:
                graph.capture_end()
            graphs[token] = (graph, out)
        graph, out = graphs[token]
        if warm:
            if (site, step) not in events:
                events[site, step] = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            graph.replay()
        else:
            begin, end = events[site, step]
            begin.record()
            graph.replay()
            end.record()
        # Subsequent projections reuse the graph pool. Q, K, V and gate outputs
        # remain live outside it. Raw outputs are immediately rescaled.
        return out.clone() if full or model.p == "BF16" else out

    def matrix(op, args, site, step):
        if op["family"] != "matrix":
            return table.dispatch(op, args, site, step)
        bound = table.bind(op, site)
        return run(site, step, args[::2],
                   lambda *xs: bound(*(t for pair in zip(xs, args[1::2]) for t in pair)))

    def projection(x, packed, call, site, step):
        return run(site, step, (x,), lambda a: linear(model.p, a, packed, call))

    model.execute = table.dispatch if full else matrix
    model.projection = projection if full else None

    def forward():
        observed.clear()
        model.step, model.cache = 0, DynamicCache()
        logits = [model.forward(gpu[:, :length])]
        for i in range(length, gpu.shape[1]):
            sweep.add_(1)
            logits.append(model.forward(gpu[:, i:i+1]))
        if (len(observed) != len(sequence) or set(observed) != sequence.keys()
                or model.cache.get_seq_length() != stored["request"]["kv_length"]):
            raise ValueError("projection calls or KV length changed")
        return torch.cat(logits, dim=1).argmax(dim=-1).cpu().tolist()

    try:
        tokens = forward()
        for _ in range(policy["warmup"] - 1):
            forward()
        warm = False
        samples = [[] for _ in range(steps)]
        roles = [defaultdict(list) for _ in range(steps)]
        for _ in range(policy["replay"]):
            if forward() != tokens:
                raise ValueError("model output tokens changed during measurement")
            totals = [0.] * steps
            for (site, step), (begin, end) in events.items():
                ms = begin.elapsed_time(end)
                if not 0 < ms < math.inf:
                    raise ValueError("invalid projection interval")
                totals[step] += ms
                if not full:
                    roles[step][site.rsplit(".", 1)[-1]].append(ms)
            for step, ms in enumerate(totals):
                samples[step].append(ms)
        result = []
        for step in range(steps):
            keys = [k for (_, t), k in sequence.items() if t == step]
            row = dict(step=step, calls=len(keys), samples_ms=samples[step])
            if not full:
                ops = [table.entries[k]["contract"] for k in keys]
                row.update(ops=sum(2 * op["m"] * op["n"] * op["k"] for op in ops),
                           operand_bytes=sum(map(traffic, ops)), roles=roles[step],
                           backends=Counter(table.entries[k]["implementation"]["backend"] for k in keys))
            result.append(row)
        return dict(steps=result, tokens=tokens)
    finally:
        model.execute = model.projection = model.cache = None
