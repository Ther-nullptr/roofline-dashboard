"""Agent-facing commands and evidence checks without a GPU or recorded winners."""
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from native_l1 import pipeline, policy
from native_l1.__main__ import main
from native_l1.backends import Candidate, Context, Unsupported, cublaslt, cutlass, triton
from native_l1.backends.cutlass_catalog import split_options
from native_l1.contracts import DEFAULT, digest, physical, read_config
from native_l1.discovery import discovery_key
from native_l1.evaluation import audit, functional
from native_l1.evaluation.numerics import check_evidence
from native_l1 import records
from native_l1.records import code_id
from native_l1.runtime import identity


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.cfg = read_config(DEFAULT.with_name("smoke.json"))

    def test_plan_cannot_change_contract_or_insert_winners(self):
        for plan in ({"measurement": {"peak": 0.8}}, {"precisions": ["INT4"]},
                     {"tools": {"cublaslt": {"token": "guess"}}},
                     {"tools": {"cutlass": {"diagnostic_fast": True}}},
                     {"tools": {"cutlass": {"tile": [16, 32, 32]}}},
                     {"tools": {"triton": {"site": "layer_0"}}},
                     {"tools": {"tvm": {"meta_schedule": {"space": "custom"}}}},
                     {"tools": {"cublaslt": {"recommendations": False}}},
                     {"tools": {"cutlass": {"integer_split_k": [1, 0]}}},
                     {"tools": {"cutlass": {"fp8_split_k": [2, 4], "split_k_policy": "underfilled"}}},
                     {"budget": {"search_s": 99999}}, {"tools": {}}):
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                policy.apply(self.cfg, plan)

    def test_narrow_selection_without_mutating_defaults(self):
        plan = dict(tools={"cutlass": {"precisions": ["BF16"]}}, budget={"search_s": 15}, reason="pilot")
        result = policy.apply(self.cfg, plan)
        self.assertEqual(result["tools"], plan["tools"])
        self.assertEqual(result["agent_reason"], "pilot")
        self.assertEqual(result["budget"], {"search_s": 15, "tool_timeout_s": 300})
        self.assertEqual(self.cfg["budget"]["search_s"], 1200)
        self.assertEqual(len(self.cfg["tools"]), 3)

    def test_disabled_tool_has_no_import_or_config_path(self):
        from importlib.util import find_spec
        self.assertIsNone(find_spec("native_l1.backends.tvm"))
        for name in ("tvm", "tilelang"):
            with patch("sys.stdin", io.StringIO(json.dumps({"tools": {name: {}}}))):
                with self.assertRaisesRegex(ValueError, "tools"):
                    read_config("-")
            with self.assertRaisesRegex(ValueError, "tools"):
                policy.apply(self.cfg, {"tools": {name: {}}})

    def test_plan_does_not_drop_an_existing_tool_limit(self):
        selected = policy.apply(self.cfg, {"tools": {"cublaslt": {}}})
        self.assertEqual(selected["tools"]["cublaslt"]["recommendations"], 4)
        for value in (5, "auto"):
            with self.assertRaises(ValueError):
                policy.apply(self.cfg, {"tools": {"cublaslt": {"recommendations": value}}})

    def test_profiler_axes_are_explicit_and_validated(self):
        options = dict(raster_order=["along_m", "along_n"], swizzle_size=[1, 4])
        policy.validate({"cutlass": options})
        op = dict(precision="BF16", m=2048, n=4096, k=4096)
        for _, _, args in cutlass.requests(op, options):
            self.assertIn("--swizzle_size=1,4", args)
            self.assertIn("--raster_order=along_m,along_n", args)
        for invalid in (dict(swizzle_size=[3]), dict(raster_order=["unknown"])):
            with self.assertRaises(ValueError):
                policy.validate({"cutlass": invalid})

    def test_stdin_policy_stdout_json(self):
        env = dict(device=None, tools={"cutlass": dict(available=False)})
        with patch("native_l1.hardware.probe", return_value=env), patch("sys.stdout", new_callable=io.StringIO) as out:
            with patch("sys.stdin", io.StringIO('{"tools":{"cutlass":{}}}')):
                self.assertEqual(main(["probe", "--precision", "BF16", "--policy", "-"]), 0)
            plan = json.loads(out.getvalue())["plan"]
            self.assertEqual(plan["tools"], {"cutlass": {}})
            self.assertEqual(plan["requested"], ["BF16"])
            with self.assertRaises(ValueError):
                main(["run", "--config", "-", "--policy", "-"])

    def test_eligibility_distinguishes_skips_from_gaps(self):
        op = dict(precision="INT8", family="matrix")
        available = dict(available=True, families=["matrix"], matrix_precisions=["BF16"])
        self.assertEqual(policy.eligibility(op, {"families": ["scale"]}, available)[0], "excluded")
        self.assertEqual(policy.eligibility(op, {}, available)[0], "unsupported")
        self.assertEqual(policy.eligibility(op, {}, {"available": False})[0], "missing")
        self.assertEqual(policy.eligibility(dict(op, precision="BF16"), {}, available)[0], "eligible")

    def test_triton_cost_model_is_only_omitted_on_explicit_policy(self):
        kernel = SimpleNamespace(configs=[object(), object()], keys=["M", "N", "K"],
                                 early_config_prune=object(), fn=object(), perf_model=object())
        self.assertEqual(triton._matrix_tuner(kernel, "upstream"), (kernel, "P0"))
        captured = {}
        def autotune(**kwargs):
            captured.update(kwargs)
            return lambda inner: inner
        with patch.dict("sys.modules", triton=SimpleNamespace(autotune=autotune)):
            self.assertEqual(triton._matrix_tuner(kernel, "early_only"), (kernel.fn, "P1"))
            self.assertIs(captured["configs"], kernel.configs)
            self.assertIs(captured["key"], kernel.keys)
            self.assertEqual(captured["prune_configs_by"], {"early_config_prune": kernel.early_config_prune})
            kernel.user_defined_pre_hook = True
            with self.assertRaises(Unsupported):
                triton._matrix_tuner(kernel, "early_only")

    def test_optional_grid_cut_has_no_device_name_or_unknown_tile_fallback(self):
        events = []
        opts = dict(fp8_split_k=[1, 2, 4], split_k_policy="underfilled")
        ctx = Context(None, {"sms": 20}, opts, lambda event, **kw: events.append(kw))
        op = dict(precision="FP8", m=2048, n=4096)
        self.assertEqual(split_options(op, ctx, [(128, 256)])["fp8_split_k"], [1])
        self.assertEqual(events[-1]["min_ctas"], 256)
        self.assertEqual(split_options(dict(op, m=1), ctx, [(128, 256)]), opts)
        self.assertEqual(split_options(op, ctx, [(0, 0)]), opts)
        self.assertEqual(split_options(op, ctx, []), opts)
        self.assertEqual(opts["fp8_split_k"], [1, 2, 4])
        ctx.options = dict(fp8_split_k=[1, 2, 4])
        self.assertEqual(split_options(op, ctx, [(128, 256)]), ctx.options)

    def test_config_edits_do_not_change_core(self):
        with patch("native_l1.records.file_hash", side_effect=lambda p: p.name) as hashed:
            code_id(core=True)
            folders = {call.args[0].parent.name for call in hashed.call_args_list}
            self.assertFalse({"tests", "experiments", "configs"} & folders)
            self.assertTrue({"models", "backends", "runtime", "evaluation"} <= folders)
            hashed.reset_mock()
            code_id()
            self.assertIn("configs", {call.args[0].parent.name for call in hashed.call_args_list})

    def test_mutated_registration_rejected_before_resume_probes_or_workers(self):
        with patch.object(records, "read_registration", return_value={"config": {}}), \
                patch.object(records, "rows", return_value=iter([dict(event="registered", registration="x")])), \
                patch.object(pipeline.hardware, "probe") as probe, patch.object(pipeline.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "registration changed"):
                pipeline.run(None, resume=True)
            probe.assert_not_called()
            run.assert_not_called()


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.op = dict(precision="BF16", family="matrix", phase="prefill", m=2, n=8, k=4, workspace=512,
                       inputs=[{"shape": [2, 4]}, {"shape": [8, 4]}])
        self.key = digest(self.op)
        self.uid = discovery_key(physical(self.op), "cublaslt")
        group = dict(contract=self.op, calls=[["a", 0], ["b", 0]], inputs={"a/0": []},
                     baseline={"backend": "model"})
        capture = dict(groups={self.key: group}, request={"observed_contracts": 3})
        self.state = dict(capture={"BF16": capture}, discovery={}, formal={}, replay={})
        self.reg = dict(schema=2, config=dict(precisions=["BF16"], tools={"cublaslt": {}}),
                        environment=dict(device={"sms": 20}, tools={
                            "cublaslt": dict(available=True, families=["matrix"])}))

    def test_inspection_needs_no_tuner(self):
        with patch.object(audit, "rows", return_value=[]):
            report = audit.inspection(Path("unused"), self.reg, self.state)
        self.assertEqual(report["groups"][self.key]["tools"]["cublaslt"]["discovery"], self.uid)
        self.assertEqual(report["groups"][self.key]["calls"], 2)
        self.assertEqual(report["mode"], "inspect")
        self.assertNotIn("entries", report)

    def test_baseline_heuristic_does_not_cover_a_tuner(self):
        self.state["discovery"][self.uid] = dict(backend="cublaslt", status="no_result",
                                                reason=None, implementations=[])
        rows = [dict(event="heuristic", backend=name, key=self.uid, status=0, returned=0)
                for name in ("model", "cublaslt")]
        with patch.object(audit, "rows", return_value=rows):
            report = audit.coverage(None, self.reg, self.state, True)
        self.assertEqual(report["tools"]["cublaslt"]["zero_recommendations"], 1)
        self.assertEqual(report["observed"], 3)
        self.assertEqual(report["selected"], 1)
        self.assertEqual(report["published_calls"], 0)

    def test_profiler_exit_is_not_an_empty_success_and_csv_edits_are_rejected(self):
        uid = discovery_key(physical(self.op), "cutlass")
        self.reg["config"]["tools"] = {"cutlass": {}}
        self.state["discovery"][uid] = dict(backend="cutlass", status="error",
                                           reason="process failed", implementations=[])
        row = dict(event="profiler", backend="cutlass", key=uid, exit=-8, command=["--split_k_mode=parallel"],
                   view="row", csv="example.csv", rows=0, malformed=0, valid_timings=0, sha256=None)
        with patch.object(audit, "rows", return_value=[row]):
            report = audit.coverage(Path("."), self.reg, self.state, True)
            tool = report["tools"]["cutlass"]
            self.assertEqual((tool["exit_-8"], tool["empty_success"]), (1, 0))
            self.assertEqual(report["observations"][uid][0]["requested"], ["--split_k_mode=parallel"])
            row.update(exit=0, sha256="expected")
            with patch.object(audit, "file_hash", return_value="changed"):
                with self.assertRaisesRegex(ValueError, "CSV changed"):
                    audit.coverage(Path("."), self.reg, self.state, True)

    def test_functional_requires_separate_evidence_even_for_the_first_lt_token(self):
        data = dict(backend="cublaslt", config={"token": "same", "level": "P0"},
                    source="upstream", sha256={}, files=[], workspace=0)
        group = self.state["capture"]["BF16"]["groups"][self.key]
        group["baseline"] = dict(data, source="baseline")
        self.state["discovery"][self.uid] = dict(backend="cublaslt", status="returned", implementations=[data])
        self.state["validation"] = {(self.key, identity(data), "baseline"): dict(
            event="validated", backend="cublaslt", graph_input="a/0", numeric={"a/0": {}})}
        with patch.object(functional, "rows", return_value=[]):
            report = functional.summary(None, self.reg, self.state)
        self.assertEqual(report["failures"]["missing_validation"], 1)
        self.assertFalse(report["validated"])

    def test_full_forward_checks_every_call_without_fallback(self):
        expected = dict(steps=2, kv_length=9, tokens="frozen")
        original = self.state["capture"]["BF16"]
        original["request"].update(expected)
        table = SimpleNamespace(dispatch=lambda op, args: None)
        def collect(cfg, p, dispatch):
            for site in cfg["sites"]:
                dispatch(self.op, (), site, 0)
            return expected
        with patch.object(pipeline.llama, "collect", collect):
            report = pipeline._static_forward({"sites": ["a", "b"]}, "BF16", original, table)
            self.assertEqual(report, dict(status="passed", calls=2, steps=2, kv_length=9))
            with self.assertRaisesRegex(ValueError, "call sequence"):
                pipeline._static_forward({"sites": ["a"]}, "BF16", original, table)

    def comparison(self):
        self.reg.update(schema=3, runtime="test")
        self.reg["config"]["measurement"] = policy = read_config()["measurement"]
        group = self.state["capture"]["BF16"]["groups"][self.key]
        base = dict(backend="model", config={}, source="baseline", sha256={}, workspace=0, files=[])
        data = dict(backend="cublaslt", config={"token": "token", "level": "P0"}, source="upstream",
                    sha256={}, workspace=0, files=[])
        group.update(baseline=base, inputs={tag: [digest(tag), digest("w")] for tag in ("a/0", "b/0")})
        bid, uid = identity(base), identity(data)
        self.state["discovery"][self.uid] = dict(backend="cublaslt", status="returned",
                                                reason=None, implementations=[data])

        def timing(stage, seed):
            probes = policy["warmup"] if stage == "screen" else policy["formal"]
            series = {bid: [1.] * policy[stage], uid: [.9] * policy[stage]}
            return dict(samples_ms=series, mode="warm_anchor", seed=seed, before=[1.] * probes, after=[1.] * probes)

        def numeric():
            return {tag: dict(points=16, int32_checked=0, relative_l2=0., peak=0.) for tag in group["inputs"]}

        screen = dict(event="screen", key=self.key, id=uid, backend="cublaslt", source="upstream",
                      input="a/0", numeric=numeric(), timing=timing("screen", 11))
        self.rows = [dict(event="heuristic", key=self.uid, status=0, returned=1, backend="cublaslt"),
                     dict(event="recommended", key=self.uid, token="token", rank=0, backend="cublaslt"), screen]
        formal = dict(finalists={bid: base, uid: data}, baseline=bid, precision="BF16", input="a/0",
                      numeric=numeric(), timing=timing("formal", 23), capture_sha256=digest(group),
                      screen_sha256={uid: digest(screen)})
        replay = dict(formal_sha256=digest(formal), timing=timing("replay", 47), verified=2,
                      decision=dict(status="improved", selected=uid))
        self.state["formal"][self.key], self.state["replay"][self.key] = formal, replay
        return group, screen, formal, replay

    def build(self):
        with patch.object(audit, "rows", return_value=self.rows):
            return pipeline.build_table(None, self.reg, self.state)

    def test_missing_nomination_screen_or_replay_binding_fails_closed(self):
        _, screen, _, replay = self.comparison()
        table, decisions, coverage = self.build()
        self.assertEqual(table["entries"][self.key]["id"], screen["id"])
        self.assertEqual((decisions, coverage["published_calls"]), ({"improved": 1}, 2))
        with patch.object(audit, "rows", return_value=self.rows[:1]):
            with self.assertRaisesRegex(ValueError, "nomination"):
                audit.coverage(None, self.reg, self.state, False)
        self.rows.pop()
        with self.assertRaisesRegex(ValueError, "screen"):
            self.build()
        self.rows.append(screen)
        replay["formal_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "different comparison"):
            self.build()

    def test_old_screens_still_require_actual_checks_and_timing(self):
        _, screen, formal, replay = self.comparison()
        self.reg["schema"] = 2
        del screen["input"], formal["capture_sha256"], formal["screen_sha256"]
        replay["formal_sha256"] = digest(formal)
        self.build()
        self.rows[-1] = dict(event="screen", key=self.key, id=screen["id"])
        with self.assertRaisesRegex(ValueError, "numeric"):
            self.build()
        self.rows[-1] = screen
        del screen["timing"]
        with self.assertRaisesRegex(ValueError, "screen timing"):
            self.build()

    def test_capture_and_finalist_receipts_are_bound(self):
        group, screen, _, _ = self.comparison()
        group["inputs"]["a/0"][0] = digest("different tensor")
        with self.assertRaisesRegex(ValueError, "different capture"):
            self.build()
        _, screen, _, _ = self.comparison()
        screen["timing"]["samples_ms"][screen["id"]][0] = .88
        with self.assertRaisesRegex(ValueError, "different screens"):
            self.build()

    def test_incomplete_checks_cannot_pass_with_consistent_hashes(self):
        for stage in ("screen", "formal"):
            for field in ("input", "numeric", "tag", "points", "peak", "relative_l2"):
                with self.subTest(stage=stage, field=field):
                    _, screen, formal, replay = self.comparison()
                    row = screen if stage == "screen" else formal
                    if field in ("input", "numeric"):
                        del row[field]
                    elif field == "tag":
                        del row["numeric"]["b/0"]
                    else:
                        row["numeric"]["a/0"][field] = 1
                    formal["screen_sha256"][screen["id"]] = digest(screen)
                    replay["formal_sha256"] = digest(formal)
                    with self.assertRaises(ValueError):
                        self.build()

    def test_timing_requires_both_sides_valid_anchors_and_registered_rounds(self):
        for stage in ("screen", "formal", "replay"):
            for field in ("candidate", "baseline", "before", "after", "seed", "mode"):
                with self.subTest(stage=stage, field=field):
                    _, screen, formal, replay = self.comparison()
                    timing = dict(screen=screen, formal=formal, replay=replay)[stage]["timing"]
                    if field == "candidate":
                        timing["samples_ms"][screen["id"]].pop()
                    elif field == "baseline":
                        del timing["samples_ms"][formal["baseline"]]
                    elif field in ("before", "after"):
                        timing[field][0] = 0
                    else:
                        del timing[field]
                    with self.assertRaisesRegex(ValueError, stage + " timing"):
                        self.build()

    def test_integer_staging_and_quantization_bytes(self):
        policy = read_config()["measurement"]
        sample = dict(points=16, int32_checked=0, relative_l2=0., peak=0.)
        op = dict(self.op, precision="INT8")
        inputs = {"a/0": []}
        check_evidence(op, inputs, {"a/0": sample}, "model", policy)
        with self.assertRaisesRegex(ValueError, "INT32"):
            check_evidence(op, inputs, {"a/0": sample}, "cublaslt", policy)
        sample["int32_checked"] = 16
        check_evidence(op, inputs, {"a/0": sample}, "cublaslt", policy)
        op["family"] = "scale"
        check_evidence(op, inputs, {"a/0": {"exact_bytes": 8}}, "model", policy)
        with self.assertRaisesRegex(ValueError, "byte"):
            check_evidence(op, inputs, {"a/0": {"exact_bytes": 2}}, "model", policy)


class ReplayTests(unittest.TestCase):
    def test_nvfp4_token_is_checked_after_real_scale_binding_without_search(self):
        calls = []
        cfg = dict(version=1, token="aa")
        plan = SimpleNamespace(obj=1, lib=object(), version=1)
        plan.algorithm = lambda rank, token: (calls.append(("check", rank, token)) or (cfg, 0))
        plan.launch = lambda *a: calls.append(("launch", *a[3:5])) or 0
        scale = lambda *a: calls.append(("scales", *a[1:])) or 0
        tensor = lambda ptr: SimpleNamespace(data_ptr=lambda: ptr)
        torch = SimpleNamespace(empty=lambda *a, **kw: tensor(0), uint8="u8")
        candidate = Candidate("cublaslt", "upstream", cfg, ("lt.so",))
        ctx = Context(Path("unused"), {}, {}, None)
        with patch.dict("sys.modules", torch=torch), patch.object(cublaslt, "Plan", return_value=plan), \
                patch.object(cublaslt, "function", return_value=scale), \
                patch.object(cublaslt, "raw_output", return_value=tensor(8)), patch.object(cublaslt, "stream"):
            run = cublaslt.load(dict(precision="NVFP4", workspace=8), candidate, ctx)
            self.assertEqual(calls, [])
            run(*map(tensor, (1, 2, 3, 4)))
            run(*map(tensor, (1, 2, 5, 6)))
        self.assertEqual(calls, [("scales", 3, 4), ("check", -1, "aa"),
                                 ("launch", 3, 4), ("launch", 5, 6)])
