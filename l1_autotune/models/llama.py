"""Llama-3 Linear boundaries shared by capture and table-driven inference."""
from pathlib import Path

from ..contracts import contract, digest, file_hash, workspace_bytes
from .quantization import encode, operands, weights


def assets(cfg):
    checkpoint, corpus = Path(cfg["checkpoint"]), Path(cfg["dataset"])
    files = sorted(checkpoint.glob("*.safetensors"))
    if not files or not corpus.is_file():
        raise FileNotFoundError("set L1_MODEL (local safetensors) and L1_WIKITEXT (test parquet)")
    files += [checkpoint / name for name in ("config.json", "tokenizer.json", "tokenizer_config.json",
              "special_tokens_map.json", "model.safetensors.index.json") if (checkpoint / name).is_file()]
    return dict(checkpoint={p.name: file_hash(p) for p in files}, wikitext=file_hash(corpus))


def tokens(cfg):
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg["checkpoint"], local_files_only=True, use_fast=True)
    text = "\n\n".join(pq.read_table(cfg["dataset"], columns=["text"])["text"].to_pylist())
    stream = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    load = cfg["load"]
    width = load["prefill"] + load["decode"]
    starts = [load["offset"] + i * max(4096, width) for i in range(load["batch"])]
    if starts[-1] + width > stream.numel():
        raise ValueError("window exceeds WikiText-2 test stream")
    return torch.stack([stream[i:i+width] for i in starts]), starts


def projection_groups(merged):
    if merged:
        return (("self_attn", "qkv", ("q_proj", "k_proj", "v_proj")),
                ("self_attn", "o_proj", ("o_proj",)),
                ("mlp", "gate_up", ("gate_proj", "up_proj")),
                ("mlp", "down_proj", ("down_proj",)))
    return tuple((section, name, (name,)) for section, _, names in projection_groups(True) for name in names)


class Session:
    """One request, including a single growing KV cache. The caller supplies the L1 dispatch."""
    def __init__(self, cfg, precision, execute):
        import torch
        from transformers import AutoModelForCausalLM
        from transformers.cache_utils import DynamicCache

        self.p, self.execute = precision, execute
        device = torch.cuda.current_device()
        self.workspace = workspace_bytes(cfg, torch.cuda.get_device_properties(device).total_memory)
        self.allow_fast = cfg.get("allow_fp8_fast_accum", False)
        self.cache, self.step = DynamicCache(), 0
        self.model = model = AutoModelForCausalLM.from_pretrained(
            cfg["checkpoint"], torch_dtype=torch.bfloat16, local_files_only=True,
            use_safetensors=True, low_cpu_mem_usage=True, attn_implementation="sdpa")
        if (model.config.model_type, model.config.hidden_size, len(model.model.layers),
                model.config.vocab_size) != ("llama", 4096, 32, 128256):
            raise ValueError("checkpoint does not match Meta-Llama-3-8B")
        groups = projection_groups(precision in cfg["merged_projections"])
        for index, layer in enumerate(model.model.layers):
            for section, label, names in groups:
                self._install(getattr(layer, section), names, f"layers.{index}.{section}.{label}")
        self._install(model, ("lm_head",), "lm_head")
        model.cuda().eval()

    def _install(self, parent, names, site):
        import torch

        layers = [getattr(parent, name) for name in names]
        if any(layer.bias is not None for layer in layers):
            raise ValueError("only bias-free Llama projections are supported")
        widths = [layer.out_features for layer in layers]
        k, n = layers[0].in_features, sum(widths)
        matrices = [layer.weight.detach().cuda() for layer in layers]
        packed = weights(self.p, torch.cat(matrices) if len(layers) > 1 else matrices[0])
        owner = self

        def project(x):
            flat = x.reshape(-1, k).contiguous()
            phase = "prefill" if owner.step == 0 else "decode"

            def call(family, *args):
                op = contract(owner.p, phase, family, flat.shape[0], n, k, args, owner.workspace,
                              allow_fp8_fast_accum=owner.allow_fast)
                return owner.execute(op, args, site, owner.step)

            activation = encode(owner.p, flat, call)
            y = call("matrix", *operands(activation, packed))
            return y.view(*x.shape[:-1], n)

        # Transformers consumes the Q/K/V and Gate/Up slices separately.
        # Their common input issues exactly one physical projection.
        pending = {}

        class Projection(torch.nn.Module):
            def __init__(self, name, width):
                super().__init__()
                self.name, self.in_features, self.out_features = name, k, width

            def forward(self, x):
                if len(names) == 1:
                    return project(x)
                if not pending:
                    pending["input"] = x
                    pending.update(zip(names, project(x).split(widths, dim=-1)))
                if pending["input"] is not x:
                    raise ValueError(f"{site} projections do not share a single input")
                value = pending.pop(self.name)
                if len(pending) == 1:
                    pending.clear()
                return value

        for name, width in zip(names, widths):
            setattr(parent, name, Projection(name, width))

    def forward(self, ids):
        """Run the supplied new tokens and compute the real last-position Head."""
        import torch
        before = self.cache.get_seq_length()
        outputs = self.model.model(input_ids=ids, past_key_values=self.cache, use_cache=True,
                                   return_dict=True)
        self.cache = outputs.past_key_values
        if self.cache.get_seq_length() != before + ids.shape[1]:
            raise ValueError("KV cache did not advance by the input length")
        logits = self.model.lm_head(outputs.last_hidden_state[:, -1:, :])
        if logits.dtype != torch.bfloat16 or not torch.isfinite(logits).all().item():
            raise ValueError("invalid model output")
        self.step += 1
        return logits


def collect(cfg, precision, execute, *, session=None):
    import torch
    length = cfg["load"]["prefill"]
    with torch.inference_mode():
        if session is None:
            model = Session(cfg, precision, execute)
            ids, starts = tokens(cfg)
        else:
            from transformers.cache_utils import DynamicCache
            if not session:
                session.update(model=Session(cfg, precision, execute), window=tokens(cfg))
            model = session["model"]
            model.cache, model.step, model.execute = DynamicCache(), 0, execute
            ids, starts = session["window"]
        gpu = ids.cuda()
        model.forward(gpu[:, :length])
        for i in range(length, ids.shape[1]):
            model.forward(gpu[:, i:i+1])
        result = dict(starts=starts, tokens=digest(ids.tolist()), steps=model.step,
                      kv_length=int(model.cache.get_seq_length()), head="last_position")
        # Release the previous capture's callbacks and KV buffers between passes.
        model.execute = model.cache = None
        return result
