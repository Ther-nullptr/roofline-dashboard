"""Agent-facing commands and evidence checks without a GPU or recorded winners."""
import io
from functools import lru_cache
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from l1_autotune import pipeline, policy
from l1_autotune.__main__ import main
from l1_autotune.backends import Candidate, Context, Unsupported, cublaslt, cutlass, triton
from l1_autotune.contracts import DEFAULT, digest, physical, read_config
from l1_autotune.discovery import discovery_key
from l1_autotune.evaluation import audit, functional
from l1_autotune.evaluation.numerics import check_evidence
from l1_autotune import records
from l1_autotune.records import code_id
from l1_autotune.runtime import identity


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
        self.assertEqual(result["tools"], {"cutlass": dict(self.cfg["tools"]["cutlass"], precisions=["BF16"])})
        self.assertEqual(result["agent_reason"], "pilot")
        self.assertEqual(result["budget"], {"search_s": 15, "tool_timeout_s": 300})
        self.assertEqual(self.cfg["budget"]["search_s"], 1200)
        self.assertEqual(len(self.cfg["tools"]), 3)

    def test_partial_overrides_preserve_axes_and_explicit_scope(self):
        defaults = read_config()
        self.assertEqual(policy.apply(defaults, {"budget": {"search_s": 10}})["tools"], defaults["tools"])
        override = {"tools": {"cutlass": {"profiler_iterations": 2}, "triton": {}}}
        with patch("sys.stdin", io.StringIO(json.dumps(override))):
            cfg = read_config("-")
        self.assertEqual(set(cfg["tools"]), {"cutlass", "triton"})
        self.assertEqual(cfg["tools"]["triton"], defaults["tools"]["triton"])
        result = policy.apply(cfg, {"tools": {"cutlass": {"swizzle_size": [1]}}})
        self.assertEqual(result["tools"]["cutlass"], dict(defaults["tools"]["cutlass"],
                                                         profiler_iterations=2, swizzle_size=[1]))

    def test_disabled_tool_has_no_import_or_config_path(self):
        from importlib.util import find_spec
        self.assertIsNone(find_spec("l1_autotune.backends.tvm"))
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

    def test_per_precision_budgets_and_phase_overrides(self):
        plan = {"tools": {"cublaslt": {
            "timeout_s": 80, "decode": {"timeout_s": 60},
            "by_precision": {"BF16": {"timeout_s": 40, "decode": {"timeout_s": 20, "max_checks": 512}}}
        }}}
        cfg = policy.apply(read_config(search="guided_extended"), plan)
        opts = cfg["tools"]["cublaslt"]
        self.assertEqual([policy.tool_options(opts, ph, p)["timeout_s"]
                          for p in ("FP8", "BF16") for ph in policy.PHASES], [80, 60, 40, 20])
        self.assertEqual(policy.tool_options(opts, "decode", "BF16")["max_checks"], 512)
        self.assertEqual(policy.tool_options(opts, "prefill", "BF16")["max_checks"], 131072)
        for change in ({"timeout_s": 21}, {"max_checks": 513}):
            with self.assertRaisesRegex(ValueError, "exceeds"):
                policy.apply(cfg, {"tools": {"cublaslt": {"by_precision": {"BF16": {"decode": change}}}}})

    def test_precision_scope_does_not_change_timing_or_grant_permissions(self):
        for name, change in (("cutlass", {"profiler_iterations": 9}),
                             ("cutlass", {"profiler_warmup": 2}),
                             ("cutlass", {"profiler_sleep_ms": 1}),
                             ("cutlass", {"bf16_split_k": [1, 2]}),
                             ("triton", {"timeout_s": 301}),
                             ("cublaslt", {"custom_find": True})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                policy.apply(self.cfg, {"tools": {name: {"by_precision": {"BF16": {"decode": change}}}}})
        for scope in ({"unknown": {}}, {"BF16": {"timeout_s": False}}, {"FP8": {"prefill": {"site": "q"}}}):
            with self.assertRaises(ValueError):
                policy.validate({"cutlass": {"by_precision": scope}})

    def test_only_target_precision_changes_eligibility_and_phase_sharing(self):
        opts = {"by_precision": {"FP8": {"decode": {"families": ["scale"]}}}}
        policy.validate({"triton": opts})
        op = dict(precision="FP8", phase="decode", family="matrix")
        tool = dict(available=True, families=["matrix"])
        self.assertEqual(policy.eligibility(op, opts, tool)[0], "excluded")
        self.assertEqual(policy.eligibility(dict(op, precision="BF16"), opts, tool)[0], "eligible")
        self.assertTrue(policy.phase_specific(opts, "FP8"))
        self.assertFalse(policy.phase_specific(opts, "BF16"))

    def test_compare_requires_shared_tools_policy_and_budget(self):
        from l1_autotune.evaluation.points import compare
        runs = {}
        for mode in ("native", "guided_extended"):
            tools = dict(cublaslt=dict(version=1, method=mode, available=True, families=["matrix"]),
                         cutlass=dict(version="example", profiler=f"/{mode}/profiler"))
            runs[mode] = dict(config=read_config(search=mode), code="same", schema=15, assets={}, runtime="test",
                              environment=dict(device={"uuid": "same"}, tools=tools))
        with patch.object(pipeline, "verified_registration", return_value=runs["native"]), \
                patch.object(pipeline, "index", return_value=dict(capture={})), \
                patch.object(audit, "coverage", return_value=dict(tools={}, errors=[])), \
                patch.object(Path, "write_text"), patch.object(Path, "replace"):
            report = pipeline.verify(Path("runs"), points=True, publish=True)
        self.assertEqual(report["accuracy"]["implementation_error"]["reference"], "same_encoded_operands")
        self.assertEqual(report["accuracy"]["quantization_loss"],
                         dict(status="not_evaluated", stage="model_integration"))
        extended = runs["guided_extended"]
        cfg = extended["config"]
        extended.update(schema=16, guided=dict(ceiling=cfg))
        with patch.object(records, "rows", return_value=[]), patch.object(records, "verified_registration", side_effect=runs.__getitem__), \
                patch.object(pipeline, "verify", return_value=report) as verify:
            self.assertEqual(compare("native", "guided_extended")["accuracy"], report["accuracy"])
            for obj, change in ((extended["environment"]["tools"]["cublaslt"], {"version": 2}),
                                (extended["environment"]["tools"]["cublaslt"], {"families": []}),
                                (cfg["tools"]["triton"], {"decode": {"fast_accum": "off"}}),
                                (cfg["tools"]["cublaslt"], {"max_checks": 1}),
                                (cfg["budget"], {"search_s": 1})):
                with self.subTest(change=change), patch.dict(obj, change), self.assertRaises(ValueError):
                    compare("native", "guided_extended")
            self.assertEqual(verify.call_count, 2)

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

    def test_cutlass_supplement_reuses_bindings_and_skips_equivalent_splits(self):
        op = dict(precision="FP8", m=64, n=128, k=512, workspace=1 << 24)
        regular, stream = "cutlass_basic", "cutlass_basic_stream_k"
        cfg = dict(kernel=regular, library_sha256="lib", split=1, parallel=False,
                   stream_k=False, transpose=False, output_order="row")
        old = [cfg, dict(cfg, split=2), dict(cfg, parallel=True, split=2)]
        options = dict(fp8_split_k=[1, 2, 3, 4], stream_k_splits=[1, 2, 4], nvmmh=False, timeout_s=10,
                       _previous_options=dict(fp8_split_k=[1, 2], stream_k_splits=[1, 2]),
                       _previous=dict(implementations=[dict(config=c) for c in old]))
        ctx = Context(Path(), {}, options, lambda *a, **kw: None)
        inv = ({regular, stream}, [], {regular}, {n: dict(precision="FP8", order="row") for n in (regular, stream)})
        queries = []

        def binder(op, cfg, ctx, so):
            def query(args, scratch, required, query):
                queries.append(cfg["split"])
                required.value = {3: 2, 4: 4}[cfg["split"]] * op["m"] * op["n"] * 4
            return query

        with patch.object(Path, "mkdir"), patch.object(cutlass, "inventory", return_value=inv), \
                patch.object(cutlass, "_binder", side_effect=binder), \
                patch.object(cutlass.subprocess, "run", return_value=SimpleNamespace(returncode=0, stderr="", stdout="")) as run:
            list(cutlass._profile(op, (), ctx, {}, Path("exe"), Path("lib"), "bridge", "lib", {}))
        self.assertEqual(queries, [3, 4])
        commands = [call.args[0] for call in run.call_args_list]
        self.assertEqual(len(commands), 3)
        self.assertTrue(all("--split_k_slices=4" in cmd for cmd in commands))
        self.assertEqual(sum("--split_k_mode=parallel" in cmd for cmd in commands), 1)
        self.assertEqual(sum(f"--kernels={stream}" in cmd for cmd in commands), 1)

    def test_bf16_supplement_does_not_repeat_single_slice(self):
        op = dict(precision="BF16", m=64, n=64, k=256)
        opts = dict(bf16_split_k=[1, 2, 4], _previous_options={"bf16_split_k": [1, 2]})
        ctx = Context(Path(), {}, opts, lambda *a, **kw: None)
        calls = list(cutlass.profile_groups(op, opts, {"gemm"}, {}, ctx, {"gemm"}))
        self.assertEqual(len(calls), 2)
        for _, _, params, _, _ in calls:
            self.assertIn("--split_k_mode=parallel", params)
            self.assertIn("--split_k_slices=4", params)

    def test_stdin_policy_stdout_json(self):
        env = dict(device=None, tools={"cutlass": dict(available=False)})
        with patch("l1_autotune.hardware.probe", return_value=env), patch("sys.stdout", new_callable=io.StringIO) as out:
            with patch("sys.stdin", io.StringIO('{"tools":{"cutlass":{}}}')):
                self.assertEqual(main(["probe", "--precision", "BF16", "--policy", "-"]), 0)
            plan = json.loads(out.getvalue())["plan"]
            self.assertEqual(plan["tools"], {"cutlass": read_config()["tools"]["cutlass"]})
            self.assertEqual(plan["projections"]["BF16"], "split")
            self.assertEqual(plan["requested"], ["BF16"])
            with self.assertRaises(ValueError):
                main(["discover", "--config", "-", "--policy", "-"])

    def test_eligibility_distinguishes_skips_from_gaps(self):
        op = dict(precision="INT8", family="matrix")
        available = dict(available=True, families=["matrix"], matrix_precisions=["BF16"])
        self.assertEqual(policy.eligibility(op, {"families": ["scale"]}, available)[0], "excluded")
        self.assertEqual(policy.eligibility(op, {}, available)[0], "unsupported")
        self.assertEqual(policy.eligibility(op, {}, {"available": False})[0], "missing")
        self.assertEqual(policy.eligibility(dict(op, precision="BF16"), {}, available)[0], "eligible")

    def test_triton_early_only_preserves_upstream_pruning_and_configs(self):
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

    def test_triton_telemetry_uses_cuda_uuid_for_both_sources(self):
        device = {"uuid": "0123456789abcdef0123456789abcdef"}
        target = "GPU-01234567-89ab-cdef-0123-456789abcdef"
        with patch.object(triton.subprocess, "check_output", return_value=f"{target}, 1234\n") as smi:
            self.assertEqual(triton._sm_clock(device)["max_sm_mhz"], 1234)
            self.assertEqual(smi.call_args.args[0][1:3], ["-i", target])
            smi.return_value = "GPU-other, 999\n"
            with self.assertRaisesRegex(RuntimeError, "UUID mismatch"):
                triton._sm_clock(device)
            smi.return_value = f"{target}, [N/A]\n"
            nvml = SimpleNamespace(nvmlInit=lambda: None, nvmlShutdown=lambda: None, NVML_CLOCK_SM="sm",
                                   NVMLError=RuntimeError,
                                   nvmlDeviceGetHandleByUUID=lambda uuid: "handle" if uuid == target.encode() else None,
                                   nvmlDeviceGetMaxClockInfo=lambda h, c: 987 if (h, c) == ("handle", "sm") else -1)
            with patch.dict("sys.modules", pynvml=nvml):
                self.assertEqual(triton._sm_clock(device), dict(uuid=target, max_sm_mhz=987, source="nvml"))
                with patch.object(nvml, "nvmlInit", side_effect=OSError("NVML unavailable")), \
                        self.assertRaisesRegex(triton._ClockUnavailable, "NVML unavailable"):
                    triton._sm_clock(device)
            with patch.dict("sys.modules", pynvml=None), self.assertRaises(triton._ClockUnavailable):
                triton._sm_clock(device)

    def test_triton_auto_uses_lazy_clock_and_only_retries_model_gaps(self):
        events = []
        ctx = Context(None, {}, {}, lambda event, **kw: events.append((event, kw)))
        entry = SimpleNamespace(configs=[], perf_model=object(), early_config_prune=None, configs_top_k=10)
        fallback = SimpleNamespace(configs=[], perf_model=None, early_config_prune=None)
        def original(attrs):
            return [999]

        model = SimpleNamespace(nvsmi=original)
        model.get_clock_rate_in_khz = lru_cache()(lambda: model.nvsmi(["clocks.max.sm"])[0] * 1000)
        self.assertEqual(model.get_clock_rate_in_khz(), 999000)

        def search(launch):
            return triton._search_matrix(entry, ctx, False, launch)

        with patch.dict("sys.modules", {"kernels.matmul_perf_model": model}), \
                patch.object(triton, "_matrix_sources", return_value={}), \
                patch.object(triton, "_sm_clock", return_value=dict(max_sm_mhz=1234)) as clock:
            self.assertIs(search(lambda k: k)[0], entry)
            clock.assert_not_called()
            self.assertEqual(search(lambda k: model.get_clock_rate_in_khz())[0], 1234000)
            self.assertEqual(events[-2], ("triton_clock", dict(adapter="host_uuid", fast_accum=False, max_sm_mhz=1234)))
            self.assertIs(model.nvsmi, original)
            self.assertEqual(model.get_clock_rate_in_khz(), 999000)
            clock.side_effect = triton._ClockUnavailable("N/A")
            calls = []

            def launch(kernel):
                calls.append(kernel)
                return model.get_clock_rate_in_khz() if kernel is entry else "winner"

            with patch.object(triton, "_matrix_tuner", side_effect=lambda k, p:
                              (entry, "P0") if p == "upstream" else (fallback, "P1")):
                events.clear()
                self.assertEqual(search(launch), ("winner", fallback, "P1"))
                self.assertEqual(calls, [entry, fallback])
                self.assertEqual([e for e, _ in events], ["capability_gap", "native"])
                self.assertEqual(events[-1][1]["level"], "P1")
                self.assertIs(model.nvsmi, original)
                clock.side_effect = RuntimeError("dtype not supported")
                with self.assertRaisesRegex(RuntimeError, "dtype not supported"):
                    search(launch)
                ctx.options["pruning"] = "upstream"
                clock.side_effect = triton._ClockUnavailable("N/A")
                with self.assertRaises(triton._ClockUnavailable):
                    search(launch)
                ctx.options["pruning"] = "early_only"
                self.assertEqual(search(launch), ("winner", fallback, "P1"))
                self.assertEqual(calls, [entry, fallback, entry, entry, fallback])

                def reject_dtype():
                    raise RuntimeError("dtype not supported")

                model.get_max_tensorcore_tflops = reject_dtype
                ctx.options.clear()
                result = search(lambda k: reject_dtype() if k is entry else "winner")
                self.assertEqual(result, ("winner", fallback, "P1"))

                def bandwidth():
                    return props["mem_bus_width"] * props["mem_clock_rate"]

                def estimate(throughput=1):
                    return 1 / throughput + 1 / bandwidth()

                model.get_dram_gbps = bandwidth
                model.estimate_matmul_time = estimate
                for props in ({}, {"mem_bus_width": 1}, {"mem_bus_width": 1, "mem_clock_rate": 0}):
                    self.assertEqual(search(lambda k: estimate() if k is entry else "winner")[2], "P1")
                    self.assertIn("DRAM", events[-2][1]["reason"])
                events.clear()
                props = {"mem_bus_width": 1, "mem_clock_rate": 1}
                with self.assertRaises(ZeroDivisionError):
                    search(lambda k: estimate(0) if k is entry else "winner")
                with self.assertRaises(KeyError):
                    search(lambda k: {}["mem_clock_rate"] if k is entry else "winner")
                self.assertEqual(events, [])

    def test_policy_cannot_increase_split_scope(self):
        with self.assertRaisesRegex(ValueError, "bf16_split_k"):
            policy.apply(self.cfg, {"tools": {"cutlass": {"bf16_split_k": [1, 2]}}})

    def test_per_phase_tool_options_narrowing_and_discovery_isolation(self):
        import tempfile
        from pathlib import Path
        from l1_autotune import discovery
        defaults = read_config()
        plan = {
            "tools": {
                "cutlass": {
                    "prefill": {"bf16_split_k": [1, 2], "integer_split_k": [1, 2], "fp8_split_k": [1, 2],
                                "stream_k_splits": [1, 2], "schedule_extensions": False},
                    "decode": {"bf16_split_k": [1, 2, 4, 8, 16, 32]},
                },
                "cublaslt": {},
                "triton": {"prefill": {"pruning": "upstream"}, "decode": {"pruning": "early_only"}},
            },
            "reason": "Prefill skips large Split-K; Decode retains full Split-K",
        }
        applied = policy.apply(defaults, plan)
        cut_opts = applied["tools"]["cutlass"]
        self.assertEqual(policy.tool_options(cut_opts, "prefill")["bf16_split_k"], [1, 2])
        self.assertFalse(policy.tool_options(cut_opts, "prefill")["schedule_extensions"])
        self.assertEqual(policy.tool_options(cut_opts, "decode")["bf16_split_k"], [1, 2, 4, 8, 16, 32])
        self.assertFalse(policy.tool_options(cut_opts, "decode")["schedule_extensions"])

        # Cannot expand prefill's narrowed ceiling via top-level or phase block; CAN narrow decode or global within both.
        with self.assertRaisesRegex(ValueError, "bf16_split_k"):
            policy.apply(applied, {"tools": {"cutlass": {"bf16_split_k": [1, 2, 4]}}})
        with self.assertRaisesRegex(ValueError, "bf16_split_k"):
            policy.apply(applied, {"tools": {"cutlass": {"prefill": {"bf16_split_k": [1, 2, 4]}}}} )
        with self.assertRaisesRegex(ValueError, "schedule_extensions"):
            policy.apply(applied, {"tools": {"cutlass": {"prefill": {"schedule_extensions": True}}}})
        narrow_both = policy.apply(applied, {"tools": {"cutlass": {"bf16_split_k": [1]}}})
        self.assertEqual(policy.tool_options(narrow_both["tools"]["cutlass"], "prefill")["bf16_split_k"], [1])
        self.assertEqual(policy.tool_options(narrow_both["tools"]["cutlass"], "decode")["bf16_split_k"], [1])
        decode_only = policy.apply(applied, {"tools": {"cutlass": {"phases": ["decode"], "bf16_split_k": [1, 2, 4, 8]}}})
        self.assertEqual(policy.eligibility(dict(precision="BF16", family="matrix", phase="prefill"),
                                            decode_only["tools"]["cutlass"], {"available": True, "families": ["matrix"]})[0],
                         "excluded")
        with self.assertRaisesRegex(ValueError, "phases"):
            policy.apply(decode_only, {"tools": {"cutlass": {"phases": ["prefill", "decode"]}}})
        for invalid in ({"cutlass": {"phases": ["unknown"]}},
                        {"cutlass": {"prefill": {"phases": ["prefill"]}}},
                        {"cutlass": {"prefill": {"decode": {}}}}):
            with self.assertRaises(ValueError):
                policy.validate(invalid)

        # Identical-shape M=1 lm_head: uniform tools still share one discovery_key, while phase-specific tools isolate keys.
        head_pre = dict(precision="BF16", family="matrix", phase="prefill", m=1, n=128256, k=4096, workspace=1 << 20)
        head_dec = dict(head_pre, phase="decode")
        self.assertEqual(discovery_key(head_pre, "cublaslt", applied["tools"]["cublaslt"]),
                         discovery_key(head_dec, "cublaslt", applied["tools"]["cublaslt"]))
        self.assertEqual(discovery_key(head_pre, "cublaslt", applied["tools"]["cublaslt"]),
                         discovery_key(head_pre, "cublaslt"))
        k_pre = discovery_key(head_pre, "cutlass", cut_opts)
        k_dec = discovery_key(head_dec, "cutlass", cut_opts)
        self.assertNotEqual(k_pre, k_dec)
        self.assertNotEqual(discovery_key(head_pre, "cutlass", decode_only["tools"]["cutlass"]),
                            discovery_key(head_dec, "cutlass", decode_only["tools"]["cutlass"]))

        # _invoke passes resolved per-phase options to tune(), and audit._check_sources enforces per-phase schedule_extensions.
        seen_opts = {}
        reg = dict(config=applied, schema=8, environment={"device": {}, "tools": {"cutlass": {"available": True}}})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "results.jsonl").write_text("")
            fake_mod = SimpleNamespace(tune=lambda op_, args_, ctx_: (seen_opts.setdefault(op_["phase"], dict(ctx_.options)) and ()))
            with patch.object(discovery.hardware, "module", return_value=fake_mod):
                discovery._invoke(root, "cutlass", reg, head_pre, (), 30, 0.0)
                discovery._invoke(root, "cutlass", reg, head_dec, (), 30, 0.0)
        self.assertEqual(seen_opts["prefill"]["bf16_split_k"], [1, 2])
        self.assertNotIn("prefill", seen_opts["prefill"])
        self.assertEqual(seen_opts["decode"]["bf16_split_k"], [1, 2, 4, 8, 16, 32])

        from l1_autotune.backends.cutlass import nomination
        variant_cfg = dict(kernel="cutlass_identity2_bf16", transpose=False, output_order="row",
                           split=1, parallel=False, stream_k=False, swizzle=1, raster="heuristic",
                           cluster=[1, 1, 1, 1, 1, 1], tile=[64, 64, 32], stages=3,
                           schedule_variant=True, compile_swizzle="Identity2", level="P1", library_sha256="lib1")
        impl = dict(backend="cutlass", source="official_template", config=variant_cfg,
                    files=["lib.so"], sha256={"lib.so": "lib1"}, workspace=0)
        # This archived policy enabled schedule variants for one phase.
        cut_opts["decode"]["schedule_extensions"] = True
        reg_audit = dict(config=applied, schema=8,
                         environment={"tools": {"cutlass": {"library_sha256": "lib1",
                                                            "schedules": {"cutlass_identity2_bf16": {"variant": True, "swizzle": "Identity2"}}}}})
        ev = {k_dec: {("lib1", nomination(variant_cfg))}, k_pre: {("lib1", nomination(variant_cfg))}}
        audit._check_sources(None, {"discovery": {k_dec: {"backend": "cutlass", "implementations": [impl]}}},
                             ev, {k_dec: head_dec}, reg_audit)
        with self.assertRaisesRegex(ValueError, "schedule variant not authorized"):
            audit._check_sources(None, {"discovery": {k_pre: {"backend": "cutlass", "implementations": [impl]}}},
                                 ev, {k_pre: head_pre}, reg_audit)

    def test_template_and_experiment_edits_do_not_change_core(self):
        with patch("l1_autotune.records.file_hash", side_effect=lambda p: p.name) as hashed:
            code_id(core=True)
            folders = {call.args[0].parent.name for call in hashed.call_args_list}
            self.assertFalse({"tests", "experiments", "configs"} & folders)
            self.assertTrue({"models", "backends", "runtime", "evaluation"} <= folders)
            hashed.reset_mock()
            code_id()
            self.assertIn("experiments", {call.args[0].parent.name for call in hashed.call_args_list})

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
                self.assertFalse(audit.coverage(Path("."), self.reg, self.state, False, deep=False)["source_audit"])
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
        table = SimpleNamespace(dispatch=lambda op, args, site, step: None)

        def collect(cfg, p, dispatch, **kwargs):
            for site in cfg["sites"]:
                dispatch(self.op, (), site, 0)
            return expected

        with patch.object(pipeline.llama, "collect", collect), patch("l1_autotune.evaluation.numerics.Reference") as ref:
            ref.return_value.output.return_value = {}
            cfg = {"sites": ["a", "b"], "measurement": {}}
            report = pipeline._static_forward(cfg, "BF16", original, table)
            self.assertEqual(report["calls"], 2)
            self.assertEqual(ref.return_value.output.call_count, 2)
            with self.assertRaisesRegex(ValueError, "call sequence"):
                pipeline._static_forward(dict(cfg, sites=["a"]), "BF16", original, table)

    def comparison(self):
        self.reg.update(schema=3, runtime="test")
        self.reg["config"]["measurement"] = policy = dict(read_config()["measurement"], screen=3, replay=7, drift=.2)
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

    def test_projection_table_requires_every_layer_and_matching_site(self):
        from l1_autotune.contracts import binding_key
        group, screen, formal, replay = self.comparison()
        self.reg["schema"] = 5
        key = binding_key(self.op, "a")
        group["role"] = "a"
        group["calls"] = [["layer.0.a", 0], ["layer.1.a", 0]]
        for record in (group["inputs"], formal["numeric"], screen["numeric"]):
            record.pop("b/0", None)
        screen["key"] = key
        formal.update(capture_sha256=digest(group), screen_sha256={screen["id"]: digest(screen)},
                      qualified={screen["id"]: 2})
        replay["formal_sha256"] = digest(formal)
        for data in (self.state["capture"]["BF16"]["groups"], self.state["formal"], self.state["replay"]):
            data[key] = data.pop(self.key)
        table, _, _ = self.build()
        self.assertEqual(table["entries"][key]["role"], "a")
        formal["qualified"][screen["id"]] = 1
        with self.assertRaisesRegex(ValueError, "qualification"):
            self.build()
        group["calls"][1][0] = "layer.1.b"
        with self.assertRaisesRegex(ValueError, "projection"):
            self.build()

    def test_winner_role_timings_have_separate_inputs(self):
        _, screen, formal, replay = self.comparison()
        self.reg["schema"] = 4
        with self.assertRaisesRegex(ValueError, "role replay"):
            self.build()
        samples = dict(replay["timing"]["samples_ms"])
        samples[screen["id"]] = [0.7] * 7
        replay["additional_inputs"] = {"b/0": dict(replay["timing"], samples_ms=samples)}
        with patch.object(audit, "rows", return_value=self.rows):
            group = audit.coverage(None, self.reg, self.state, True)["groups"][self.key]
        self.assertEqual(group["role_timings"]["b/0"]["p50_ms"], 0.7)
        self.assertEqual(group["role_timings"]["a/0"]["p50_ms"], 0.9)
        self.assertEqual(group["tools"]["cublaslt"]["stages"]["P0"],
                         dict(exported=1, screened=1, formal=1, replay=1, selected=1))
        replay["additional_inputs"]["b/0"]["samples_ms"].pop(formal["baseline"])
        with self.assertRaisesRegex(ValueError, "timing"):
            self.build()

    def test_final_heuristic_truncation_is_per_mode(self):
        self.comparison()
        for regular, fast in ((True, False), (False, False), (False, True)):
            queries = [dict(self.rows[0], fast_accum=m, possibly_truncated=t)
                       for m,t in [(False, True), (False, regular), (True, fast)]]
            with patch.object(audit, "rows", return_value=queries + self.rows[1:]):
                info = audit.coverage(None, self.reg, self.state, True)
            self.assertEqual(info["tools"]["cublaslt"]["possibly_truncated"], regular or fast)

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
