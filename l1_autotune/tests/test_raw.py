"""Schema 9. Numerical cases also run on CPU if PyTorch is available."""
import unittest
from pathlib import Path
from unittest.mock import patch
from l1_autotune import pipeline

from l1_autotune.backends.triton import _exec_signature
from l1_autotune.backends import Candidate
from l1_autotune.contracts import RAW, binding_key, blocks, contract, physical, read_config
from l1_autotune.evaluation.linear_core import traffic
from l1_autotune.evaluation.points import dashboard
from l1_autotune.evaluation.audit import _check_raw, _stages
from l1_autotune.evaluation.numerics import NumericError, Reference
from l1_autotune.evaluation.timing import selection, stability
from l1_autotune.models import quantization as q
from l1_autotune.pipeline import _complete_model
from l1_autotune.runtime import freeze, identity

try:
    import torch
except ImportError:
    torch = None


class ContractTests(unittest.TestCase):
    def test_raw_output_and_shared_key(self):
        for p, dtype in RAW.items():
            op = contract(p, "prefill", "matrix", 2048, 14336, 4096, (), 32 << 20)
            self.assertEqual(op["output"]["dtype"], dtype)
            self.assertEqual(binding_key(op, "q_proj"), binding_key(op, "o_proj"))
            self.assertNotEqual(binding_key(op), binding_key(dict(op, phase="decode")))
            native = physical(op)
            self.assertEqual((native["m"], native["workspace"], native["staging"]), (2048, 32 << 20, 0))
            self.assertEqual(list(blocks(native, ("a", "w"))), [("a", "w")])
            with self.assertRaisesRegex(ValueError, "EVT"):
                physical(op, "cutlass_evt")

    def test_same_binary_distinct_initialization(self):
        config = dict(entry="k", grid=[1], threads=64, shared=0, scalars=[])
        a, b = [Candidate("triton", "upstream", dict(config, constants={"SPLIT_K": s})) for s in (1, 2)]
        self.assertNotEqual(_exec_signature(a), _exec_signature(b))
        self.assertNotEqual(identity(freeze(a, None)), identity(freeze(b, None)))

    def test_decisions(self):
        self.assertEqual(selection({}, .01)["status"], "no_winner")
        self.assertEqual(selection({"a": [1.]}, .01)["status"], "sole_valid_candidate")
        self.assertEqual(selection({"a": [1.], "b": [2.]}, .01)["status"], "strict_winner")
        self.assertEqual(stability([1.], [1.3225], .2)["performance"], "unstable")

    def test_single_candidate_skips_screen_and_stays_counted(self):
        from l1_autotune.evaluation.numerics import sample_seed

        data = freeze(Candidate("triton", "upstream", {}), None)
        uid = identity(data)
        policy = read_config()["measurement"]
        op = contract("INT8", "decode", "matrix", 1, 4, 8, (), 0)
        group = dict(contract=op, inputs={"q_proj/1": []}, calls=[["q_proj", 1]])
        check = dict(points=4, int32_checked=4, relative_l2=0., peak=0.,
                     seed=sample_seed("qualification", "q_proj", 1))
        timings = {uid: [1.] * policy["replay"]}
        formal = dict(input="q_proj/1", finalists={uid: data}, checks={uid: [check]},
                      timing=dict(samples_ms=timings), selection=selection(timings, policy["tie"]))
        replay = dict(id=uid, numeric=check, timing=formal["timing"], performance="stable", drift=0.)
        _check_raw(group, {uid: data}, {}, formal, replay, policy)
        counts = _stages([data], {}, formal, replay, False)["upstream"]
        self.assertEqual((counts["screened"], counts["formal"], counts["selected"]), (0, 1, 1))

    def test_dashboard_uses_actual_role_and_per_token_intervals(self):
        entries, groups, replay = {}, {}, {}
        for key, m, n, phase, names in [
            ("qo", 16, 64, "prefill", ["q_proj", "o_proj"]),
            ("dq", 1, 64, "decode", ["q_proj"]),
            ("sq", 64, 64, "prefill", []),
        ]:
            op = contract("INT8", phase, "matrix", m, n, 64, (), 0)
            if not names:
                op["calibration"] = "square"
                replay[key] = dict(timing=dict(samples_ms={"winner": [.8, 1., 1.3]}))
            groups[key] = dict(contract=op, calls=[["layer." + name, 0] for name in names])
            entries[key] = dict(id="winner", implementation=dict(backend="cutlass"), contract=op,
                                performance="stable")
        capture = dict(groups=groups, request=dict(observed_contracts=3, calibration_contracts=1))
        self.assertTrue(_complete_model(capture, {"qo": 1, "dq": 1}))
        self.assertFalse(_complete_model(capture, {"qo": 1, "sq": 1}))
        rows = [dict(step=step, samples_ms=ms, calls=2, ops=2000, operand_bytes=100,
                     backends={"cutlass": 2}, roles=roles) for step, ms, roles in (
                        (0, [3., 5.], dict(q_proj=[1., 2.], o_proj=[2., 3.])),
                        (1, [2., 4.], dict(q_proj=[1., 1.])),
                        (2, [4., 6.], dict(q_proj=[2., 2.])))]
        full = [dict(step=i, samples_ms=[10., 12.]) for i in range(3)]
        state = dict(capture={"INT8": capture}, replay=replay, aggregate={"INT8": dict(steps=rows)},
                     linear={"INT8": dict(steps=full)})
        points = dashboard(state, {"entries": entries})["INT8"]
        self.assertEqual(points["Square 64³"]["p50_ms"], 1.)
        self.assertEqual(points["Prefill-Q"]["p50_ms"], 1.5)
        self.assertEqual(points["Prefill-O"]["p50_ms"], 2.5)
        self.assertEqual(points["Decode-Q"]["samples"], 4)
        core = points["Decode Linear Core"]
        self.assertEqual((core["p50_ms"], core["unfused_p50_ms"], core["ai"]), (4., 11., 20))
        self.assertAlmostEqual(core["mean"], 2000 * (1/3 + 1/5) / 2e9)

    def test_diagnostic_uses_memory_only(self):
        registration = dict(mode="diagnostic", schema=9, config=dict(precisions=[]))
        state = dict(discovery={}, capture={}, aggregate={}, linear={}, execution={})
        table = dict(entries={}, runtime="test")
        with patch.object(pipeline, "verified_registration", return_value=registration), \
             patch.object(pipeline, "index", return_value=state), \
             patch.object(pipeline, "build_table", return_value=(table, {}, {})), \
             patch.object(Path, "write_text") as write:
            result = pipeline.verify(Path("runs"), publish=True, points=True)
            write.assert_not_called()
            self.assertEqual(result["mode"], "diagnostic")
            self.assertEqual(result["coverage"]["published_calls"], 0)
            self.assertEqual(result["dashboard"], {})


@unittest.skipIf(torch is None, "PyTorch optional on the offline host")
class RawTests(unittest.TestCase):
    def test_integer_scale_and_round_to_even(self):
        policy = read_config()["measurement"]
        for p, limit in (("INT8", 127), ("INT4", 7)):
            values = torch.tensor([0., 1., 3., 13., 107.])
            scale = contract(p, "decode", "scale", 5, 1, 6, (values,), 0)
            self.assertEqual(scale["rounding"], "mul_fp32_reciprocal")
            factors = q.original(p, "scale", values)
            self.assertEqual(factors[0], 1.)
            Reference(scale, (values,), policy).output(factors)
            x = torch.tensor([[-1000., -1.5, -.5, .5, 1.5, 1000.]])
            codes = q.original(p, "quantize", x, factors[:1])
            self.assertEqual(codes.tolist(), [[-limit, -2, 0, 0, 2, limit]])

    def test_readonly_rescale_axes(self):
        for m, n in ((1, 7), (5, 5), (3, 6)):
            for dtype in (torch.float32, torch.int32):
                x = torch.arange(m*n, dtype=dtype).view(m, n)
                saved = x.clone()
                sa, sw = torch.arange(m) + .25, torch.arange(n) + .5
                expected = (saved.float() * sa[:, None] * sw[None, :]).bfloat16()
                for _ in range(2):
                    self.assertTrue(torch.equal(q.dequantize(x, sa, sw), expected))
                self.assertTrue(torch.equal(x, saved))
                self.assertTrue(torch.equal(q.dequantize(x, sa[:1], sw[:1]), (x.float() * .125).bfloat16()))

    def test_fp8_representative_rejects_missed_error_without_another_launch(self):
        from unittest.mock import Mock
        from l1_autotune.models.capture import Group
        op = contract("FP8", "decode", "matrix", 1, 4096, 16, (), 0)
        args = (torch.ones((1,16)), torch.ones((4096,16)))
        binding, qualifier = Mock(), Mock()
        group = Group(op, None, None, qualifier)
        policy = read_config()["measurement"]
        for step in (1,2):
            group.apply(args, "layers.0.mlp.down_proj", step, policy)
            ref = qualifier.check.call_args.args[0]
            j = next(iter(set(ref.representative.col.tolist()) - set(ref.col.tolist())))
            out = torch.full((1,4096), 16.)
            out[0,j] = 0
            binding.run.return_value = out
            ref.output(out)
            with self.assertRaises(NumericError):
                ref.check(binding, args)
        self.assertEqual(binding.run.call_count, 2)

    def test_all_encodings(self):
        torch.manual_seed(33)
        policy = read_config()["measurement"]
        for p in RAW:
            with self.subTest(precision=p):
                a, w = [q.weights(p, torch.randn(rows, 64).bfloat16()) for rows in (4, 8)]
                args = q.matrix_args(a, w)
                self.assertEqual(len(args), 4 if p == "NVFP4" else 2)
                op = contract(p, "prefill", "matrix", 4, 8, 64, args, 0)
                ref = Reference(op, args, policy)
                def decode(code, *scale):
                    if p == "INT4":
                        raw = torch.stack([code & 15, code >> 4], dim=-1).reshape(len(code), -1)
                        return torch.where(raw >= 8, raw.int() - 16, raw.int()).float()
                    if p == "NVFP4":
                        raw = torch.stack([code & 15, code >> 4], dim=-1).reshape(len(code), -1)
                        levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6])
                        dots = levels[(raw & 7).long()] * torch.where(raw < 8, 1, -1)
                        return dots * q.untile(scale[1], len(code), 64).float().repeat_interleave(16, 1)
                    return code.float()
                out = (decode(*a) @ decode(*w).T).to(getattr(torch, RAW[p]))
                self.assertEqual(ref.output(out)["points"], 32)
                self.assertEqual(traffic(op), sum(t.numel()*t.element_size() for t in (*args, out)))
                out[0, 0] = out[0, 0] + 1 if p.startswith("INT") else float("inf")
                with self.assertRaises(NumericError):
                    ref.output(out)
