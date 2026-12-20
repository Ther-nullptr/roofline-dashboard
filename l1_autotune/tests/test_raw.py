"""Numerical cases also run on CPU if PyTorch is available."""
import unittest
from pathlib import Path
from unittest.mock import patch
from l1_autotune import pipeline

from l1_autotune.backends.triton import _exec_signature
from l1_autotune.backends import Candidate
from l1_autotune.contracts import RAW, binding_key, blocks, contract, physical, read_config
from l1_autotune.evaluation.linear_core import traffic
from l1_autotune.evaluation.contest import matrix_selections
from l1_autotune.evaluation.points import dashboard, compare
from l1_autotune.evaluation.audit import _check_raw, _check_strict, _stages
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

    def test_formal_only_table_and_points_share_one_contract(self):
        from l1_autotune.evaluation.points import operator_points
        data = freeze(Candidate("triton", "upstream", {}), None)
        uid = identity(data)
        op = contract("BF16", "prefill", "matrix", 8, 8, 8, (), 0)
        key = binding_key(op)
        group = dict(contract=op, calls=[["attn.q_proj", 0], ["attn.o_proj", 0]])
        times = {uid: [1.] * 11 + [2.] * 10}
        pick = selection(times, .01)
        checks = [dict(relative_l2=.0001, peak=.0002, representative=dict(relative_l2=.0003, peak=.0006)),
                  dict(relative_l2=.0004, peak=.0005)]
        event = dict(finalists={uid: data}, selection=pick, strict_selection=pick,
                     timing=dict(samples_ms=times), checks={uid: checks})
        state = dict(capture={"BF16": dict(groups={key: group})}, formal={key: event})
        reg = dict(schema=15, config=read_config(), environment=dict(device={}), runtime="test")
        for profile in ("loose", "strict"):
            table, result = pipeline._operator_table(None, reg, state, profile)
            self.assertEqual(result["incomplete"], [])
            points = operator_points(state, table)["BF16"]
            self.assertEqual(list(points), ["Prefill Q/O"])
            self.assertEqual(points["Prefill Q/O"]["samples"], 21)
            self.assertEqual(points["Prefill Q/O"]["throughput"], 1024 / 1e9)
            self.assertEqual(points["Prefill Q/O"]["implementation_error"],
                             dict(max_relative_l2=.0004, max_peak=.0006))
            self.assertNotIn("implementation_error", table["entries"][key])
        event["strict_selection"] = selection({}, .01)
        strict, report = pipeline._operator_table(None, reg, state, "strict")
        self.assertEqual(strict["entries"], {})
        self.assertEqual(report["incomplete"], ["BF16"])

    def test_decisions(self):
        self.assertEqual(selection({}, .01)["status"], "no_winner")
        self.assertEqual(selection({"a": [1.]}, .01)["status"], "sole_valid_candidate")
        self.assertEqual(selection({"a": [1.], "b": [2.]}, .01)["status"], "strict_winner")
        self.assertEqual(stability([1.], [1.3225], .2)["performance"], "unstable")

    def test_single_candidate_skips_screen_and_stays_counted(self):
        from l1_autotune.evaluation.numerics import sample_seed

        data = freeze(Candidate("triton", "upstream", {}), None)
        uid = identity(data)
        policy = dict(read_config()["measurement"], replay=7, drift=.2)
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
        state["formal"] = {"sq": dict(timing=dict(samples_ms={"winner": [0.6] * 21}))}
        points = dashboard(state, {"entries": entries}, intervals={"INT8": dict(steps=rows)})["INT8"]
        square = points["Square 64³"]
        self.assertEqual((square["statistic"], square["samples"], square["p50_ms"]), ("final_p50", 21, .6))
        self.assertEqual(points["Prefill-Q"]["statistic"], "replay_p50")
        self.assertEqual(points["Decode-Q"]["samples"], 4)
        self.assertAlmostEqual(points["Decode Linear Core"]["throughput"], 2000 / 4 / 1e9)

    def test_legacy_fp8_nominations_keep_separate_selections(self):
        from l1_autotune.evaluation.numerics import sample_seed
        policy = read_config()["measurement"]
        op = contract("FP8", "decode", "matrix", 1, 4, 8, (), 0)
        group = dict(contract=op, inputs={"q/1": []}, calls=[["q", 1]])
        candidates = {k: dict(backend="triton") for k in ("a", "b")}
        times = {k: [t] * policy["formal"] for k, t in (("a", 1.), ("b", 2.))}
        def score(value):
            return dict(relative_l2=value, peak=value, points=4, int32_checked=0,
                        seed=sample_seed("qualification", "q", 1))
        event = dict(input="q/1", finalists=candidates, timing=dict(mode="l2_sweep", samples_ms=times),
                     checks={"a": [score(.002)], "b": [score(.0001)]},
                     nominees=dict(loose=["a"], strict=["b"]),
                     selection=selection({"a": times["a"]}, policy["tie"]),
                     strict_selection=selection({"b": times["b"]}, policy["tie"]))
        _check_raw(group, candidates, {}, event, None, policy)
        _check_strict(group, event, None, policy)
        event["checks"]["b"][0]["representative"] = score(.002)
        with self.assertRaisesRegex(ValueError, "Strict nomination"):
            _check_strict(group, event, None, policy)

    def test_strict_nominee_can_win_loose_without_another_timing(self):
        from l1_autotune.evaluation.numerics import sample_seed
        policy = read_config()["measurement"]
        op = contract("BF16", "decode", "matrix", 1, 4, 8, (), 0)
        group = dict(contract=op, calls=[["q", 1]], inputs={"q/1": []})
        candidates = {i: dict(backend="cublaslt") for i in ("algo21", "algo13")}
        timing = dict(mode="l2_sweep", samples_ms={"algo21": [.061760] * 21, "algo13": [.058368] * 21})
        score = dict(points=4, int32_checked=0, relative_l2=.0001, peak=.0002,
                     seed=sample_seed("qualification", "q", 1))
        checks = {"algo21": [dict(score, representative=dict(score, peak=.007))], "algo13": [score]}
        loose, strict = matrix_selections(timing, checks, group["calls"], policy, "BF16")
        self.assertEqual((loose["selected"], strict["selected"]), ("algo13", "algo13"))
        event = dict(input="q/1", finalists=candidates, checks=checks, timing=timing,
                     nominees=dict(loose=["algo21"], strict=["algo13"]),
                     selection=loose, strict_selection=strict)
        _check_raw(group, candidates, {}, event, None, policy, shared=True)
        _check_strict(group, event, None, policy, shared=True)
        event["selection"] = selection({"algo21": timing["samples_ms"]["algo21"]}, policy["tie"])
        _check_raw(group, candidates, {}, event, None, policy)
        with self.assertRaisesRegex(ValueError, "formal selection changed"):
            _check_raw(group, candidates, {}, event, None, policy, shared=True)

    def test_shared_selection_checks_every_call_and_representative(self):
        policy = read_config()["measurement"]
        valid = dict(relative_l2=0., peak=0.)
        loose_only = dict(valid, representative=dict(valid, peak=.003))
        timing = dict(samples_ms={"partial": [1.], "fast": [2.], "slow": [3.]})
        checks = dict(partial=[valid], fast=[valid, loose_only], slow=[valid, valid])
        loose, strict = matrix_selections(timing, checks, range(2), policy)
        self.assertEqual((loose["selected"], strict["selected"]), ("fast", "slow"))
        checks["slow"][0] = loose_only
        self.assertIsNone(matrix_selections(timing, checks, range(2), policy)[1]["selected"])

    def test_bf16_profile_changes_only_bf16(self):
        from l1_autotune.evaluation.numerics import strict_policy
        policy = read_config()["measurement"]
        timing = dict(samples_ms={"x": [1.]})
        checks = {"x": [dict(relative_l2=.0015, peak=.006)]}
        for p in ("BF16", "FP8", "NVFP4"):
            loose, strict = matrix_selections(timing, checks, [0], policy, p)
            self.assertEqual(loose["selected"], "x")
            self.assertEqual(strict["selected"], "x" if p == "BF16" else None)
        old = {k: v for k, v in policy.items() if not k.startswith("bf16_")}
        self.assertEqual(strict_policy(old, "BF16")["peak"], .0009)

    def test_forward_reuses_strict_receipt_and_audits_failure(self):
        from types import SimpleNamespace
        from l1_autotune.evaluation.audit import _after_failures
        from l1_autotune.evaluation import reselect as pipeline
        from l1_autotune.evaluation.numerics import sample_seed
        cfg = read_config()
        limits = cfg["measurement"]
        calls = [["q_proj", 0]]
        samples = {"a": [1.], "b": [2.], "c": [3.]}
        f = dict(timing=dict(samples_ms=samples), checks={
            i: [dict(relative_l2=.001 if i == "a" else 0., peak=0.)] for i in samples},
            selection=selection(samples, .01), strict_selection={"selected": "b"})
        state = dict(formal={"k": f}, replay={"k": {"id": "a"}},
                     strict_replay={"k": {"id": "b"}}, aggregate={})
        failure = NumericError("L2", kind="matrix_error", relative_l2=.005, peak=0.,
                               seed=sample_seed("static", "q_proj", 0))
        failure.location = ("k", "q_proj", 0)
        with patch.object(pipeline, "_chain", side_effect=[failure, None]) as run, \
                patch.object(pipeline, "append", side_effect=lambda root, event, **kw: kw), \
                patch.object(pipeline, "replay") as replay:
            pipeline._forward_profile(None, dict(config=cfg), state, "FP8", {},
                                      {"k": SimpleNamespace(calls=calls)}, strict=False)
        self.assertEqual(run.call_count, 2)
        replay.assert_not_called()
        self.assertEqual(state["replay"]["k"]["id"], "b")
        self.assertEqual(_after_failures(dict(calls=calls), f, "loose", samples, limits), f["selection"])
        f["backfills"]["loose"][0]["numeric"]["relative_l2"] = .001
        with self.assertRaisesRegex(ValueError, "invalid forward failure"):
            _after_failures(dict(calls=calls), f, "loose", samples, limits)

    def test_forward_exhaustion_never_crosses_profiles(self):
        from l1_autotune.evaluation.reselect import next_choice
        policy = read_config()["measurement"]
        f = dict(timing=dict(samples_ms={"a": [1.], "b": [2.]}),
                 checks={i: [dict(relative_l2=0., peak=0.)] for i in "ab"},
                 selection={"selected": "b"}, strict_selection={"selected": "b"},
                 backfills={"loose": [{"failed": "a"}]})
        self.assertIsNone(next_choice(f, [0], policy, "loose")["selected"])
        self.assertEqual(next_choice(f, [0], policy, "strict")["selected"], "a")

    def test_reselection_keeps_a_completed_forward_backfill(self):
        from l1_autotune.evaluation import reselect
        cfg = read_config()
        group = dict(contract=dict(family="matrix", precision="FP8"))
        state = dict(capture={"FP8": dict(groups={"q": group})},
                     formal={"q": dict(backfills={"loose": [{"failed": "first"}]})},
                     execution={"FP8": dict(worst=dict(relative_l2=.002, peak=.004))},
                     aggregate={"FP8": "already measured"}, linear={}, strict_execution={},
                     strict_aggregate={}, strict_linear={})
        reg = dict(config=cfg, parent=dict(root="source", ledger="digest"))
        with patch.object(reselect.records, "verified_registration"), \
                patch.object(reselect, "file_hash", return_value="digest"), \
                patch.object(reselect.records, "index", return_value=state):
            self.assertEqual(reselect.inherit(reg)["aggregate"]["FP8"], "already measured")

    def test_offline_comparison_pairs_profiles_and_flags_missing_points(self):
        meta = dict(environment=dict(device={"uuid": "a"}), assets={}, code="same", schema=15)
        runs = [dict(meta, config={"search": s}) for s in ("native", "guided_extended")]
        runs[1].update(schema=16, guided=dict(ceiling=runs[1]["config"]))
        base = dict(workload="same", coverage=dict(tools={}, errors=[]), missing=[], incomplete=[])
        reports = [dict(base, dashboard={"FP8": {"Q": dict(p50_ms=t, contract_id="q")},
                                         "BF16": {"Q": dict(p50_ms=t, contract_id="b")}},
                        strict={"dashboard": {"FP8": {"K": dict(p50_ms=2.)} if t == 2 else {},
                                              "BF16": {"Q": dict(p50_ms=3., contract_id="b")}}})
                   for t in (2., 1.)]
        with patch("l1_autotune.records.rows", return_value=[]), patch("l1_autotune.records.verified_registration", side_effect=runs), \
             patch.object(pipeline, "verify", side_effect=reports):
            pairs = compare("a", "b")["points"]
        self.assertEqual([(r["precision"], r["profile"], r["speedup"]) for r in pairs],
                         [("BF16", "loose", 2.), ("BF16", "strict", 1.),
                          ("FP8", "loose", 2.), ("FP8", "strict", None)])

    def test_bf16_only_publishes_both_tables(self):
        config = read_config()
        config["precisions"] = ["BF16"]
        reg = dict(config=config, schema=11)
        group = dict(contract=dict(family="matrix"))
        rec = dict(groups={"k": group}, request=dict(observed_contracts=1))
        state = dict(capture={"BF16": rec}, discovery={}, formal={}, replay={}, execution={}, aggregate={}, linear={},
                     strict_execution={}, strict_aggregate={}, strict_linear={})
        table = dict(entries={}, runtime="test")
        with patch.object(pipeline, "verified_registration", return_value=reg), \
                patch.object(pipeline, "index", return_value=state), \
                patch.object(pipeline, "build_table", return_value=(dict(table), {}, {})), \
                patch.object(pipeline, "_raw_table", return_value=(dict(table), {}, {})), \
                patch.object(Path, "write_text") as write, patch.object(Path, "replace") as move:
            result = pipeline.verify(Path("runs"), publish=True)
        self.assertEqual([m.args[0].name for m in move.call_args_list], ["lookup.json", "lookup.strict.json"])
        self.assertIn('"profile":"strict"', write.call_args.args[0])
        self.assertEqual(result["strict"]["missing_by_precision"], {"BF16": ["k"]})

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
