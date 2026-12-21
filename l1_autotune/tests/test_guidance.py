"""Offline checks of the review boundary and incremental discovery."""
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from l1_autotune import guidance, pipeline, policy, records
from l1_autotune.backends import cutlass
from l1_autotune.contracts import DEFAULT, binding_key, contract, digest, encode, file_hash, read_config
from l1_autotune.discovery import remaining_budget
from l1_autotune.evaluation import contest


class GuidedTests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(read_config(), precisions=["BF16", "INT8"])
        self.plan = {"tools": {"cutlass": {"integer_split_k": [1]}, "cublaslt": {}}}
        cfg, settings = guidance.setup(self.cfg, self.plan, 120)
        env = {n: dict(available=True, families=["matrix"]) for n in self.cfg["tools"]}
        self.reg = dict(config=cfg, guided=settings, schema=16, environment=dict(tools=env))
        self.op = contract("INT8", "decode", "matrix", 1, 4096, 4096, (), 256 << 20)
        self.more = {"tools": {"cutlass": {"precisions": ["INT8"], "phases": ["decode"],
                                           "integer_split_k": [1, 2, 4]}}}

    def test_cli_registers_native_or_guided_discovery(self):
        from l1_autotune.__main__ import main
        from l1_autotune.evaluation.points import _base_tools

        config = ["--config", str(DEFAULT.with_name("roofline.json")), "--diagnostic"]
        initial = DEFAULT.with_name("agent_initial.json")
        with patch.object(pipeline, "register") as register, patch("sys.stdout", io.StringIO()), \
                patch.object(pipeline, "run", return_value={"mode": "review"}):
            main(["run", *config])
            native = register.call_args.args[0]
            self.assertEqual(native["search"], "native")
            self.assertIsNone(register.call_args.kwargs["guided"])
            main(["discover", *config, "--policy", str(initial)])
            cfg = register.call_args.args[0]
            guided = register.call_args.kwargs["guided"]
            self.assertEqual(cfg["search"], "guided_extended")
            self.assertEqual(guided["plan"], json.loads(initial.read_text()))
        reg = dict(config=cfg, guided=guided, environment={})
        self.assertEqual(_base_tools(dict(config=native, environment={})), _base_tools(reg))
        extra = json.loads(DEFAULT.with_name("agent_supplement.json").read_text())
        guidance.restore(reg, dict(review_decision=dict(plan=extra)))
        self.assertEqual(set(reg["supplement"]), {"cutlass", "cublaslt"})

    def test_expansion_requires_an_agent_decision(self):
        with self.assertRaises(ValueError):
            read_config(search="extended")
        cfg = read_config(search="guided_extended")
        with self.assertRaisesRegex(ValueError, "policy"):
            guidance.setup(cfg, {}, None)
        with self.assertRaisesRegex(ValueError, "discover"):
            pipeline.register(cfg, None)

    def test_dashboard_reuses_model_intervals_across_profiles(self):
        from l1_autotune.experiments import dashboard
        groups = {"op": {"contract": {}}, "square": {"contract": {"calibration": "square"}}}
        state = dict(capture={"INT8": dict(groups=groups)})
        reg = dict(config=dict(precisions=["INT8"]), mode="diagnostic")
        with TemporaryDirectory() as tmp, patch.object(pipeline, "verify"), \
                patch.object(records, "verified_registration", return_value=reg), \
                patch.object(records, "index", return_value=state), patch.object(dashboard, "_measure") as measure, \
                patch.object(dashboard, "dashboard", side_effect=lambda *args, intervals: intervals):
            root = Path(tmp)
            for file in ("diagnostic.json", "diagnostic.strict.json"):
                table = {"entries": {"op": {"id": "same"}, "square": {"id": file}}}
                (root / file).write_text(json.dumps(table))
            with self.assertRaisesRegex(ValueError, "missing model intervals"):
                dashboard.report(root)
            measure.assert_not_called()

            def collect(paths, reg, precision, captured, profiles):
                self.assertEqual(paths["strict"], root / "diagnostic.strict.json")
                self.assertEqual(profiles["strict"], profiles["loose"])
                return dict(profiles=profiles, precision=precision, raw={profiles["loose"]: {"steps": []}})

            measure.side_effect = collect
            result = dashboard.report(root, "INT8")
            self.assertEqual(result["strict"], result["loose"])
            self.assertEqual(dashboard.report(root), result)
            self.assertEqual(dashboard.report(root, "INT8"), result)
            measure.assert_called_once()

    def test_review_then_supplement_then_locked_contest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            records.append(root, "registered", schema=16)
            events = []

            def stage(root, precision, stage):
                events.append((stage, precision))
                op = dict(self.op, precision=precision)
                key = binding_key(op)
                groups = {key: dict(contract=op, calls=[["layer.q_proj", 1]])}
                if stage == "discover":
                    records.append(root, "capture", key=precision, groups=groups)
                state = records.index(root)
                for k, name, uid, work in guidance.tasks(self.reg, state, stage == "supplement"):
                    if k == key:
                        records.append(root, "discovery", key=uid, backend=name, seconds=5,
                                       implementations=[], reason=None, status="no_result",
                                       profiler_ms={"hidden": 1.2})
                return 0

            with patch.object(pipeline, "_stage", side_effect=stage):
                view = pipeline._guided(root, self.reg, None)
                self.assertEqual(events, [("discover", "BF16"), ("discover", "INT8")])
                self.assertNotIn("hidden", json.dumps(view))
                self.assertEqual(view["discovery_remaining_s"], self.cfg["budget"]["search_s"] - 140)
                self.assertEqual(pipeline._guided(root, self.reg, None), view)
                self.assertIsNone(pipeline._guided(root, self.reg, self.more))
                self.assertIsNone(pipeline._guided(root, self.reg, None))
                self.assertEqual(events[2:], [("supplement", "INT8")])
                with self.assertRaises(ValueError):
                    pipeline._guided(root, self.reg, self.more)
            state = records.index(root)
            self.assertEqual(len(state["discovery"]), 5)
            self.assertEqual(remaining_budget(self.reg, state["discovery"]), self.cfg["budget"]["search_s"] - 25)
            group = SimpleNamespace(op=self.op)
            with patch.object(contest, "discover", side_effect=AssertionError("search after freeze")):
                batches = list(contest._batches(root, self.reg, state["discovery"], "key", group, ()))
            self.assertEqual(len(batches), 3)
            self.assertEqual(state["pool_frozen"]["decision"], digest(state["review_decision"]))
            batches[0]["implementations"].append({"changed": True})
            with self.assertRaisesRegex(ValueError, "pool"):
                guidance.restore(self.reg, state)

    def test_deferred_backend_and_no_policy_escalation(self):
        for flag in ("build_supplement", "schedule_extensions"):
            cfg = {"tools": {"cutlass": {"by_precision": {"BF16": {"decode": {flag: True}}}}}}
            with patch("sys.stdin", io.StringIO(json.dumps(cfg))), self.assertRaisesRegex(ValueError, "guided_extended"):
                read_config("-")
        self.assertFalse(guidance.batches(self.reg, self.op, "triton"))
        def restore(plan):
            guidance.restore(self.reg, dict(review_decision=dict(plan=plan)))
        restore({"tools": {"triton": {"phases": ["decode"]}}})
        self.assertEqual(len(guidance.batches(self.reg, self.op, "triton")), 1)
        self.assertFalse(guidance.batches(self.reg, dict(self.op, phase="prefill"), "triton"))
        with self.assertRaisesRegex(ValueError, "custom_find"):
            restore({"tools": {"cublaslt": {"custom_find": True}}})
        with self.assertRaisesRegex(ValueError, "budget"):
            restore({"budget": {"search_s": 100}})
        with self.assertRaisesRegex(ValueError, "repeating"):
            restore({"tools": {"cublaslt": {"recommendations": 1}}})
            guidance.batches(self.reg, self.op, "cublaslt")

    def test_extended_lt_two_distinct_receipts(self):
        ceiling = read_config(search="guided_extended")
        cfg, settings = guidance.setup(ceiling, {"tools": {"cublaslt": {"max_checks": 16}}}, None)
        reg = dict(self.reg, config=cfg, guided=settings)
        op = self.op
        first = guidance.batches(reg, op, "cublaslt")
        guidance.restore(reg, dict(review_decision=dict(plan={"tools": {"cublaslt": {"max_checks": 64}}})))
        work = guidance.batches(reg, op, "cublaslt")
        self.assertEqual(next(iter(first)), next(iter(work)))
        self.assertEqual([opts["max_checks"] for opts in work.values()], [16, 64])

    def test_automatic_scope_precedes_build_and_capture(self):
        ceiling = read_config(search="guided_extended", agent_scope=True)
        cfg, settings = guidance.setup(ceiling, {"tools": {"cutlass": {}}}, None)
        targets = ["BF16", "FP8", "NVFP4"]
        env = dict(device={}, tools={"cutlass": {"can_build": True}},
                   precision_scope=policy.precision_scope([*targets, "INT8", "INT4"]))
        with TemporaryDirectory() as tmp, patch.object(pipeline, "Path", side_effect=lambda *a: Path(tmp, *a)), \
                patch.object(pipeline.hardware, "probe", return_value=env), \
                patch.object(pipeline.llama, "assets", return_value={}), \
                patch("l1_autotune.backends.cutlass_build.prepare", return_value={}) as build:
            root = pipeline.register(cfg, "trial", guided=settings)
            reg = records.verified_registration(root)
            self.assertEqual(reg["config"]["precisions"], targets)
            self.assertEqual(reg["guided"]["ceiling"]["precisions"], targets)
            self.assertEqual(build.call_args.args[1]["precisions"], targets)
            self.assertEqual(env["precision_scope"]["excluded"], ["INT8", "INT4"])

    def test_precision_scope_respects_explicit_workloads_and_partial_support(self):
        with patch("sys.stdin", io.StringIO('{"precisions":["INT8"]}')):
            cfg = read_config("-", search="guided_extended", agent_scope=True)
        self.assertNotIn("auto_precisions", cfg)
        self.assertNotIn("auto_precisions", read_config(search="native", agent_scope=True))
        self.assertEqual(policy.precision_scope(["BF16", "INT8", "FP8"])["selected"], ["BF16", "INT8", "FP8"])

    def test_native_cutlass_does_not_trigger_an_unrequested_build(self):
        cfg, guide = guidance.setup(read_config(search="guided_extended"), {"tools": {"cublaslt": {}}}, None)
        probe = dict(device={}, tools={"cutlass": dict(available=True, can_build=True, families=["matrix"])})
        with TemporaryDirectory() as tmp, patch.object(pipeline, "Path", side_effect=lambda *a: Path(tmp, *a)), \
                patch.object(pipeline.hardware, "probe", return_value=probe), \
                patch.object(pipeline.llama, "assets", return_value={}), \
                patch("l1_autotune.backends.cutlass_build.prepare") as build:
            root = pipeline.register(cfg, "trial", guided=guide)
            build.assert_not_called()
            work = guidance.batches(records.verified_registration(root), self.op, "cutlass")
            self.assertEqual(next(iter(work.values()))["integer_split_k"], self.cfg["tools"]["cutlass"]["integer_split_k"])

    def test_untimed_profiler_evidence_checks_format_and_output(self):
        raw = """CSV Results:
Provider,Operation,A,B,D
CUTLASS,gemm,fe4m3:row,fe4m3:column,f32:row
CUTLASS,ue4m3xf4_vs16,f4:row,f4:column,f32:row
CUTLASS,gemm,s8:row,s8:column,bf16:row
"""
        with patch.object(cutlass.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout=raw)) as dry:
            self.assertEqual(cutlass.template_precisions({"gemm_flags": ["A"]}), ["FP8", "NVFP4"])
            self.assertIn("--mode=enumerate", dry.call_args.args[0])
            self.assertIn("--profiling-enabled=false", dry.call_args.args[0])

    def test_workspace_inventory_uses_the_installed_library_only(self):
        from l1_autotune.experiments import workspace
        reg = {"environment": {"tools": {"cutlass": {"library_sha256": "installed"}}}}
        rows = [dict(event="capture", groups={"key": {"contract": self.op}})]
        for library in ("installed", "extra"):
            rows.extend([dict(event="profiler", key=library, library_sha256=library),
                         dict(event="pruning", key=library, parallel_workspace=2)])
        with patch.object(records, "rows", return_value=rows):
            problems, _, _, _, pruned = workspace.inventory(Path(), reg)
        self.assertEqual(len(problems), 1)
        self.assertEqual(pruned, 2)
        self.assertEqual(workspace.changes({"a", "b"}, {"a", "c"}), dict(total=2, added=1, removed=1))

    def test_reuse_filters_precision_and_skips_original_workers(self):
        from l1_autotune.reuse import attach
        with TemporaryDirectory() as tmp:
            parent, child = Path(tmp) / "first", Path(tmp) / "second"
            parent.mkdir()
            child.mkdir()
            lib = parent / "artifacts" / "kernel"
            lib.parent.mkdir()
            lib.write_bytes(b"example")
            old = dict(self.reg, assets={}, runtime="test", code="original")
            (parent / "registration.json").write_text(encode(old))
            records.append(parent, "registered", registration=digest(old), schema=16)
            for p in ("BF16", "INT8"):
                op = dict(self.op, precision=p)
                group = dict(contract=op, calls=[["layer.q_proj", 0]])
                records.append(parent, "capture", key=p, groups={digest(op): group}, models={})
                for name in old["config"]["tools"]:
                    uid = next(iter(guidance.batches(old, op, name)))
                    records.append(parent, "discovery", key=uid, backend=name, status="returned", reason=None,
                                   implementations=[{"sha256": {"artifacts/kernel": file_hash(lib)}}], seconds=4.)
                records.append(parent, "stage_time", stage="discover", precision=p, seconds=12.)
            records.append(parent, "review_ready", pool=guidance.pool(records.index(parent)))
            new = dict(old, config=dict(old["config"], precisions=["BF16"]))
            options = dict(new["config"]["tools"])
            options["cutlass"] = dict(options["cutlass"], bf16_split_k=[1])
            with self.assertRaisesRegex(ValueError, "different discovery strategy"):
                attach(child, dict(new, config=dict(new["config"], tools=options)), parent)
            attach(child, new, parent)
            (child / "registration.json").write_text(encode(new))
            records.append(child, "registered", registration=digest(new), schema=16)
            records.append(child, "reuse_discovery", **new["discovery_source"]["summary"])
            state = records.index(child)
            self.assertEqual(list(state["capture"]), ["BF16"])
            self.assertEqual(len(state["discovery"]), 2)
            self.assertNotIn("review_ready", state)
            self.assertEqual(list(guidance.tasks(new, state, False)), [])
            self.assertTrue((child / "artifacts/kernel").samefile(lib))
            self.assertFalse(any(row["event"] == "stage_time" for row in records.rows(child)))
            records.append(parent, "changed")
            with self.assertRaisesRegex(ValueError, "ledger changed"):
                records.index(child)

    def test_extended_keeps_native_axes_and_limits_only_additions(self):
        ceiling = read_config(search="guided_extended")
        plan = {"tools": {"cutlass": {"integer_split_k": [1, 3], "stream_k_splits": [1],
                                       "swizzle_size": [1], "phases": ["decode"]},
                          "cublaslt": {"recommendations": 1, "max_checks": 16}}}
        cfg, guide = guidance.setup(ceiling, plan, None)
        reg = dict(self.reg, config=cfg, guided=guide)
        def options(name, phase="decode"):
            return next(iter(guidance.batches(reg, dict(self.op, phase=phase), name).values()))
        default = self.cfg["tools"]["cutlass"]
        cut = options("cutlass")
        self.assertEqual(set(cut["integer_split_k"]), set(default["integer_split_k"]) | {3})
        self.assertEqual(cut["stream_k_splits"], default["stream_k_splits"])
        self.assertEqual(cut["swizzle_size"], default["swizzle_size"])
        self.assertEqual(cut["_extension_axes"]["integer_split_k"], [1, 3])
        self.assertEqual(options("cutlass", "prefill")["integer_split_k"], default["integer_split_k"])
        self.assertFalse(options("cutlass", "prefill")["build_supplement"])
        self.assertEqual(options("cublaslt")["recommendations"], "auto")
        self.assertEqual(options("cublaslt")["max_checks"], 16)
        self.assertFalse(options("triton")["expand_configs"])

    def test_repair_merges_prior_phases_and_skips_block_scaled_gemm(self):
        from l1_autotune.reuse import matching_batches
        ceiling = read_config(search="guided_extended")
        plan = {"tools": {"cutlass": {"prefill": {"fp8_split_k": [1]},
                                      "decode": {"fp8_split_k": [1, 2, 4]},
                                      "stream_k_splits": [1]}, "cublaslt": {}, "triton": {}}}
        cfg, guide = guidance.setup(ceiling, plan, None)
        reg = dict(self.reg, config=cfg, guided=guide)
        legacy = dict(reg, guided={k: v for k, v in guide.items() if k != "native"})
        ops = [contract(p, ph, "matrix", 1, 4096, 4096, (), 256 << 20)
               for p in ("FP8", "NVFP4") for ph in ("prefill", "decode")]
        cap = dict(groups={binding_key(op): dict(contract=op) for op in ops})
        keys, prefixes, phases = matching_batches(reg, legacy, [cap])
        reg["discovery_source"] = dict(prefixes=prefixes, extension_phases=phases)
        decode = next(iter(guidance.batches(legacy, ops[1], "cutlass")))
        native = dict(config={})
        batch = dict(key=decode, implementations=[native, dict(config=dict(embedded=True))])
        self.assertEqual(guidance.candidates(reg, ops[0], batch), [native])
        self.assertEqual(guidance.candidates(reg, ops[1], batch), batch["implementations"])
        state = dict(capture={"work": cap}, discovery=dict.fromkeys(keys))
        tasks = {uid: work for _, name, uid, work in guidance.tasks(reg, state, False)}
        self.assertEqual(len(tasks), 1)
        work = next(iter(tasks.values()))
        self.assertEqual(len(work), 3)
        old = guidance._covered("cutlass", list(work.values())[:-1])
        self.assertEqual(old["fp8_split_k"], [1, 2, 4])
        self.assertEqual(old["stream_k_splits"], [1])
        self.assertEqual(list(work.values())[-1]["fp8_split_k"], [1, 2, 4, 8, 16, 32])
        state["discovery"].update(tasks)
        self.assertFalse(list(guidance.tasks(reg, state, False)))
