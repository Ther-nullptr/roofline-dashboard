"""Selection and binding rules. These tests do not require a CUDA runtime."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from l1_autotune import runtime
from l1_autotune.backends import Candidate, Context, nvmmh
from l1_autotune.backends.cutlass import profile_groups, _parallel_groups
from l1_autotune.evaluation.timing import selection, stability
from l1_autotune.contracts import binding_key, role_for, read_config
from l1_autotune.evaluation import audit, qualification
from l1_autotune.evaluation.linear_core import matrix_sequence
from l1_autotune.evaluation.numerics import positions, sample_seed
from l1_autotune.evaluation.timing import Timer, adjudicate, check_measurement, select_winner


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = read_config()
        self.op = dict(family="matrix", precision="FP8", m=128, n=256, k=1024)

    def test_guided_comparison_matches_ceiling_and_separates_review_time(self):
        from l1_autotune import policy
        from l1_autotune.evaluation.points import compare
        cfg = read_config(search="guided_extended")
        env = dict(device={"uuid": "A"}, tools={"cublaslt": {"version": 1}})
        native = dict(config=read_config(), code="same", schema=15, environment=env, assets={})
        narrowed = policy.apply(cfg, {"tools": {"cublaslt": {"max_checks": 100}}})
        guided = dict(native, schema=16, config=narrowed, guided={"ceiling": cfg})
        ledger = {"left": [dict(event="stage_time", stage="search", seconds=15)],
                  "right": [dict(event="stage_time", stage="discover", seconds=2),
                            dict(event="review_ready", time_ns=10**9),
                            dict(event="review_decision", time_ns=9*10**9),
                            dict(event="stage_time", stage="supplement", seconds=1),
                            dict(event="stage_time", stage="search", seconds=4)]}
        reports = [dict(workload="same", coverage=dict(tools={}, errors=[]), missing=[], incomplete=[],
                        dashboard={"FP8": {"Q": dict(p50_ms=t, contract_id="q")}}) for t in (2., 1.)]
        with patch("l1_autotune.records.verified_registration", side_effect={"left": native, "right": guided}.get), \
                patch("l1_autotune.records.rows", side_effect=ledger.get), \
                patch("l1_autotune.pipeline.verify", side_effect=reports):
            result = compare("left", "right")
            self.assertEqual(result["native"]["search_seconds"], 15)
            self.assertEqual(result["guided_extended"]["search_seconds"], 7)
            self.assertEqual(result["guided_extended"]["review_wait_seconds"], 8)
            self.assertEqual(result["points"][0]["guided_extended"]["p50_ms"], 1.)
            self.assertEqual(result["points"][0]["speedup"], 2.)
            self.assertAlmostEqual(result["summary"]["default"]["throughput_change_pct"], 100.)
            with patch.dict(guided, code="other"), self.assertRaisesRegex(ValueError, "tuning code"):
                compare("left", "right")
            changed = dict(env, tools={"cublaslt": {"version": 3}})
            with patch.dict(guided, environment=changed), self.assertRaisesRegex(ValueError, "base tools"):
                compare("left", "right")

    def test_tuner_changes_leave_runtime_identity_unchanged(self):
        from l1_autotune.pipeline import _same_environment
        previous = runtime.runtime_id()
        with patch.object(nvmmh, "prioritize", side_effect=AssertionError("search")):
            self.assertEqual(runtime.runtime_id(), previous)
        a = dict(device={"uuid": "A"}, tools=dict(triton=dict(version="1", cost_model_telemetry={})))
        b = dict(a, tools=dict(triton=dict(version="1", cost_model_telemetry={"reason": "N/A"})))
        self.assertTrue(_same_environment(a, b))
        self.assertFalse(_same_environment(a, dict(b, device={"uuid": "B"})))
        self.assertFalse(_same_environment(a, dict(b, tools=dict(triton=dict(version="2")))))

    def test_runtime_never_substitutes_another_projection(self):
        table = object.__new__(runtime.Table)
        table.entries, table.bound, table.ctx = {}, {}, None
        groups = {}
        for role in ("q_proj", "o_proj"):
            key = binding_key(self.op, role)
            site = f"layers.7.attn.{role}"
            self.assertEqual(role_for(self.op, site), role)
            data = dict(backend="cutlass_evt", config={"fast_accum": role == "o_proj"}, sha256={}, workspace=0)
            table.entries[key] = dict(role=role, contract=self.op, implementation=data, id=runtime.identity(data))
            groups[key] = dict(contract=self.op, calls=[[site, 0]])
        self.assertEqual(len(matrix_sequence(groups, table.entries)), 2)
        with patch.object(runtime, "Bound", side_effect=lambda op, data, ctx: data["config"]):
            self.assertTrue(table.bind(self.op, "layers.2.attn.o_proj")["fast_accum"])
            self.assertFalse(table.bind(self.op, "q_proj")["fast_accum"])
            with self.assertRaises(KeyError):
                table.bind(self.op)
            with self.assertRaises(KeyError):
                table.bind(self.op, "v_proj")
        table.entries.pop(key)
        with self.assertRaisesRegex(ValueError, "missing tool"):
            matrix_sequence(groups, table.entries)

    def test_backfill_checks_failed_layer_and_revisits_prefix(self):
        exports = {i: dict(backend="cutlass", id=i, config={}) for i in "abcde"}
        ranks = [list("abcd"), ["e"]]
        reg = dict(config=self.cfg, environment=dict(device={}))
        group = dict(contract=self.op)
        state = dict(capture=dict(FP8=dict(groups={"key": group})), formal={},
                     discovery=dict(tool=dict(seconds=0, implementations=list(exports.values()))),
                     shortlist=dict(key=dict(ranks=ranks, discoveries=["tool"])))
        visits = []

        def check(i, layer):
            visits.append((i, layer))
            if (i in "ab" and layer == 1) or (i == "c" and layer == 0):
                raise ValueError("outside tolerance")
            return dict(relative_l2=0, peak=0)

        sessions = []
        def collect(*args, session):
            sessions.append(session)
            q = args[-1]["key"]
            for layer in range(3):
                q.check(SimpleNamespace(check=check), layer, str(layer), 0)
            return {"key": SimpleNamespace(error=None, calls=range(3), numeric={})}

        with patch.object(qualification, "capture", side_effect=collect) as forward, \
                patch.object(qualification, "identity", side_effect=lambda data: data["id"]), \
                patch.object(qualification, "Bound", side_effect=lambda op, data, ctx: data["id"]), \
                patch.object(qualification, "append") as reject:
            result, = qualification.qualify(None, reg, state, "FP8")
        self.assertEqual(forward.call_count, 2)
        self.assertIs(sessions[0], sessions[1])
        self.assertEqual(sum(c.args[1] == "qualification_rejected" for c in reject.call_args_list), 3)
        self.assertEqual(set(result[2]), {"d", "e"})
        self.assertIn(("c", 0), visits)
        self.assertIn(("d", 1), visits)

    def test_lt_source_is_local_to_the_discovery_that_nominated_it(self):
        token = runtime.freeze(Candidate("cublaslt", "upstream", {"token": "ab"}), None)
        custom = dict(token, source="capability_enumeration")
        discovery = {"a": dict(implementations=[token]), "b": dict(implementations=[custom])}
        for key, expected in (("a", token), ("b", custom)):
            exports = qualification.contract_exports(dict(contract=self.op), {"discoveries": [key]}, discovery)
            self.assertEqual(exports, {runtime.identity(token): expected})

    def test_timer_has_no_control_probes_or_per_sample_sync(self):
        from unittest.mock import Mock
        policy = self.cfg["measurement"]
        self.assertEqual([policy[x] for x in ("short", "formal")], [5, 21])
        for stage, count, n in [("short", 5, 1), ("short", 5, 3), ("formal", 21, 1), ("formal", 21, 3)]:
            event = Mock()
            event.elapsed_time.return_value = 0.25
            timer = SimpleNamespace(policy=policy, evict=None)
            runners = {str(i): Mock() for i in range(n)}
            with patch.dict("sys.modules", torch=SimpleNamespace(cuda=SimpleNamespace(Event=lambda **kw: event))):
                timing = Timer.measure(timer, runners, stage)
            self.assertEqual(set(timing), {"samples_ms", "mode"})
            self.assertEqual([run.call_count for run in runners.values()], [count] * n)
            self.assertEqual(event.synchronize.call_count, 1)

    def test_tool_only_and_isolated_replay_failure(self):
        self.cfg['measurement'].update(replay=7, drift=.2)
        reg = dict(schema=5, config=self.cfg)
        def times(stage, **cost):
            return dict(mode="warm_anchor", before=[1], after=[1],
                        samples_ms={k: [v]*self.cfg["measurement"][stage] for k, v in cost.items()})
        formal = dict(baseline="base", finalists={"base": {"backend": "model"}},
                      timing=times("formal", base=1., bad=.5, slow=1.1, fast=1.095))
        replay = times("replay", base=1., slow=1.1, fast=1.095)
        result = adjudicate(formal, replay, reg, self.op, {"bad": "numeric"})
        self.assertEqual(result, dict(status="baseline_faster", selected="fast"))
        result = adjudicate(formal, times("replay", base=1.), reg, self.op, {"bad", "slow", "fast"})
        self.assertIsNone(result["selected"])
        self.assertIn("bad", formal["timing"]["samples_ms"])

    def test_formal_winner_only_and_no_substitution(self):
        self.cfg['measurement'].update(replay=7, drift=.2)
        reg = dict(schema=6, config=self.cfg)
        policy = self.cfg["measurement"]
        series = {k: [v]*policy["formal"] for k, v in dict(base=.5, a=1., b=.995, c=2.).items()}
        formal = dict(baseline="base", finalists={"base": {"backend": "model"}},
                      timing=dict(before=[1.], after=[1.], samples_ms=series))
        formal["selection"] = select_winner(formal, self.op, policy)
        self.assertEqual(formal["selection"], dict(selected="b", status="baseline_faster"))
        replay = dict(before=[1.], after=[1.], samples_ms={"b": [.995]*policy["replay"]})
        self.assertEqual(adjudicate(formal, replay, reg, self.op, {}), formal["selection"])
        for ids in ({"a"}, {"a", "b"}):
            with self.assertRaisesRegex(ValueError, "formal winner"):
                adjudicate(formal, dict(replay, samples_ms=dict.fromkeys(ids)), reg, self.op, {})
        replay["after"] = [1.5]
        self.assertIsNone(adjudicate(formal, replay, reg, self.op, {})["selected"])

    def test_winner_drift_uses_relative_cost_not_wall_clock(self):
        self.cfg['measurement'].update(replay=7, drift=.2)
        reg = dict(schema=7, config=self.cfg)
        trial = dict(before=[1.], after=[1.], samples_ms={"b": [1.], "w": [.8]})
        formal = dict(baseline="b", finalists={"b": {"backend": "model"}}, timing=trial)
        formal["selection"] = select_winner(formal, self.op, self.cfg["measurement"])
        replay = dict(before=[2.], after=[2.], samples_ms={"w": [1.6]})
        self.assertEqual(adjudicate(formal, replay, reg, self.op, {}), formal["selection"])
        replay["samples_ms"]["w"] = [8.]
        result = adjudicate(formal, replay, reg, self.op, {})
        self.assertEqual(result["status"], "winner_drift")
        self.assertIsNone(result["selected"])

    def test_paired_ties_and_boundary_samples(self):
        choice = selection({"a": [1.]*21, "b": [.995]*21, "c": [2.]*21}, .01)
        self.assertEqual(choice, dict(status="tied_representative", selected="b", co_leaders=["a", "b"]))
        samples = positions(301, 257, 64, boundaries=[[128, 64], [100, None]])
        self.assertEqual(len(samples), 64)
        self.assertTrue({(127, 256), (128, 256), (300, 63), (300, 64), (100, 256)} <= set(samples))

    def test_parallel_partitions_are_per_instance(self):
        calls = [("gemm", "row", ["--split_k_mode=parallel", "--split_k_slices=2,4"],
                  {"a", "b", "c"}, "P0")]
        parts = {("row", "a"): {2: None, 4: 1}, ("row", "b"): {4: 3}, ("column", "c"): {2: None}}
        actual = {next(iter(names)): args for _, _, args, names, _ in
                  _parallel_groups(calls, parts, {"a", "b", "c"})}
        self.assertEqual(set(actual), {"b", "c"})
        self.assertIn("--split_k_slices=2,3", actual["b"])
        self.assertIn("--split_k_slices=2,4", actual["c"])

    def test_runtime_axes_without_custom_catalog(self):
        opts = self.cfg["tools"]["cutlass"]
        ctx = Context(None, {}, opts, lambda *a, **kw: None)
        calls = list(profile_groups(self.op, opts, {"cutlass3x_tensorop", "cutlass_tensorop"}, {}, ctx))
        for _, _, args, names, _ in calls:
            for flag in ("--raster_order=", "--swizzle_size="):
                self.assertEqual(any(a.startswith(flag) for a in args), "cutlass3x_tensorop" in names)
        self.assertEqual([nvmmh._extent(8, n) for n in (1, 2, 3, 6)], [1, 2, 4, 8])

    def test_sample_receipts_and_worst_sites(self):
        calls = [["l0.q", 1], ["l1.q", 1]]
        group = dict(contract=self.op, calls=calls)
        seeds = [sample_seed("qualification", *call) for call in calls]
        points = [positions(128, 256, 512, seed) for seed in seeds]
        self.assertNotEqual(*points)
        self.assertEqual(points[0], positions(128, 256, 512, seeds[0]))
        self.assertNotEqual(seeds[0], sample_seed("replay", *calls[0]))
        items = [dict(seed=seed, points=512, int32_checked=0, relative_l2=l2, peak=peak)
                 for seed, l2, peak in zip(seeds, [.001, .002], [.008, .007])]
        checks = {"x": items}
        def validate():
            audit._check_calls(dict(checks=checks), {"x"}, group, {"x": dict(backend="cutlass_evt")},
                               self.cfg["measurement"], "qualification")
        validate()
        result = audit._summary(checks, calls)["x"]
        self.assertEqual((result["relative_l2"]["site"], result["peak"]["site"]), ("l1.q", "l0.q"))
        items.reverse()
        with self.assertRaisesRegex(ValueError, "sample"):
            validate()
        items.reverse()
        items[0]["peak"] = .010
        with self.assertRaisesRegex(ValueError, "peak"):
            validate()
        items.pop()
        with self.assertRaisesRegex(ValueError, "coverage"):
            validate()

    def test_nvmmh_is_a_stable_priority_not_a_candidate_source(self):
        events = []
        ctx = Context(None, {}, {}, lambda *a, **kw: events.append(kw))
        items = [Candidate("cutlass", "upstream", dict(tile=[m,128,64], stages=3, split=1))
                 for m in (64, 128, 256)]
        with patch.object(nvmmh, "version", return_value="test"), patch.object(nvmmh, "_query") as query:
            query.return_value = "SUCCESS", [(128,128,64,3,1), (256,128,64,3,2)], {}, {}
            ordered = nvmmh.prioritize(self.op, ctx, items)
            self.assertEqual(ordered, [items[1], items[0], items[2]])
            self.assertEqual(events[-1]["projected_matches"], 1)
            self.assertEqual(query.call_args.args[1], "QQSSS")
            evt = [(None, dict(c.config, stream_k=False)) for c in items]
            self.assertEqual(nvmmh.prioritize(self.op, ctx, evt, evt=True)[0], evt[1])
            self.assertEqual(query.call_args.args[1], "QQTST")
            self.assertEqual(events[-1]["scope"], "evt_proxy")
            estimates = {nvmmh.estimate_key(item.config, 1): v
                         for item, v in zip(items, [0, 27.0, 15.0])}
            query.return_value = "PROFILE_NOT_ENTIRELY_LOADED", [(128,128,64,3,1)], estimates, {}
            self.assertEqual(nvmmh.prioritize(self.op, ctx, items), [items[2], items[1], items[0]])
            self.assertEqual(events[-1]["invalid"], 1)
            self.assertEqual(len(events[-1]["estimates_us"]), 2)
            self.assertEqual(nvmmh.prioritize(self.op, Context(None, {}, {"nvmmh": False}, None), items), items)
            query.side_effect = RuntimeError("missing runtime")
            self.assertEqual(nvmmh.prioritize(self.op, ctx, items), items)
            self.assertEqual(events[-1]["status"], "unavailable")
            query.reset_mock()
            for p in ("NVFP4", "INT4"):
                self.assertEqual(nvmmh.prioritize(dict(self.op, precision=p), ctx, items), items)
            query.assert_not_called()

    def test_estimate_ties_and_evt_split_identity(self):
        cfg = dict(tile=[128, 64, 64], stages=3, stream_k=True)
        emitted = dict(cfg, generated_sha256="after-build", split=2)
        self.assertEqual(nvmmh.estimate_key(cfg, 2), nvmmh.estimate_key(emitted, 2))
        self.assertNotEqual(nvmmh.estimate_key(cfg, 1), nvmmh.estimate_key(emitted, 2))
        items = [(None, dict(cfg, stages=s)) for s in (2, 3, 4, 5)]
        values = {nvmmh.estimate_key(c, 2): v for (_, c), v in
                  zip(items, [float("nan"), 10., 10., -1.])}
        ctx = Context(None, {}, {"stream_k_splits": [1, 2]}, lambda *a, **kw: None)
        result = ("SUCCESS", [(128, 64, 64, 4, 2)], values, {})
        with patch.object(nvmmh, "version", return_value="test"), patch.object(nvmmh, "_query", return_value=result):
            ordered = nvmmh.prioritize(self.op, ctx, items, evt=True)
        self.assertEqual(ordered, [items[2], items[1], items[0], items[3]])

    def test_parallel_requires_typed_reduction(self):
        events = []
        ctx = Context(None, {}, {}, lambda *args, **kw: events.append(kw), {})
        for p in ("BF16", "FP8", "INT8", "INT4"):
            for ready in (set(), {"supported"}):
                registered = {"supported", "other"}
                calls = list(profile_groups(dict(self.op, precision=p), self.cfg["tools"]["cutlass"],
                                            registered, {}, ctx, ready))
                parallel = [names for _, _, args, names, _ in calls if "--split_k_mode=parallel" in args]
                self.assertEqual(parallel, [ready, ready] if ready else [])
                serial = [names for _, _, args, names, _ in calls if "--split_k_mode=parallel" not in args]
                self.assertEqual(serial, [registered, registered])
        self.assertTrue(any("reduction" in item.get("reason", "") for item in events))

    def test_registered_stream_k_does_not_require_a_generated_catalog(self):
        opts = dict(bf16_split_k=[1, 2], stream_k_splits=[1, 4, 8])
        ctx = Context(None, {}, opts, lambda *args, **kw: None, {})
        registered = {"vendor_stream_k_kernel", "vendor_ordinary_kernel"}
        calls = list(profile_groups(dict(self.op, precision="BF16"), opts, registered, {}, ctx, registered))
        stream = [args for _, _, args, names, _ in calls if "vendor_stream_k_kernel" in names]
        self.assertEqual(len(stream), 2)
        for args in stream:
            self.assertIn("--split_k_slices=1,4,8", args)
            self.assertNotIn("--split_k_mode=parallel", args)

    def test_joint_coverage_does_not_infer_combinations(self):
        def make(tile, stream):
            cfg = dict(tile=tile, stages=3, split=4, stream_k=stream)
            return dict(backend="cutlass_evt", config=cfg, sha256={}, workspace=0)
        candidates = [make([128, 256, 64], True), make([128, 128, 64], False)]
        axes = audit._axes(candidates, {runtime.identity(candidates[0])})
        self.assertEqual([(x["scheduler"], x["screened"]) for x in axes],
                         [("stream_k", 1), ("serial_split_k", 0)])

    def test_official_times_do_not_change_binding(self):
        from l1_autotune.discovery import _results
        a, b = [Candidate("cutlass", "upstream", {"kernel": name}) for name in ("a", "b")]
        frozen = runtime.freeze(a, None)
        a.profiler_ms = 1.5
        self.assertEqual(runtime.freeze(a, None), frozen)
        other = runtime.freeze(b, None)
        rows = [(frozen, 1.5), (other, .7)]
        self.assertEqual(_results(rows)["implementations"], [other, frozen])
        self.assertEqual(_results((r, None) for r, _ in rows)["implementations"], [frozen, other])

    def test_native_rank_uses_cached_programs_and_ignores_infinite_time(self):
        from unittest.mock import Mock
        from l1_autotune.backends import triton
        a, b, c = Mock(), Mock(), Mock()
        b.all_kwargs.return_value = {"BLOCK": 32}
        tuner = SimpleNamespace(configs_timings={b:[2.], c:[float("inf")], a:[1.]}, best_config=a, fn=Mock())
        results = list(triton._ranked(tuner, "winner", lambda _: (1,), (), {}, [], "P1", Mock()))
        self.assertEqual([r[1] for r in results], [a, b])
        self.assertEqual(results[0][0], "winner")
        self.assertEqual([r[-1] for r in results], [1., 2.])
        self.assertTrue(tuner.fn.run.call_args.kwargs["warmup"])
        self.assertEqual(tuner.fn.run.call_count, 1)

    def test_split_batches_keep_all_combinations(self):
        from l1_autotune.backends.cutlass import _batches
        group = ("gemm", "row", ["--split_k_slices=2,3", "--kernels=a,b,c"], {"a","b","c"}, "P0")
        calls = list(_batches([group], 2))
        pairs = [(name, args[0]) for _, _, args, names, _ in calls for name in names]
        self.assertCountEqual(pairs, [(name, f"--split_k_slices={s}") for name in "abc" for s in (2,3)])

    def test_bf16_parallel_queries_use_single_slice_descriptor(self):
        from l1_autotune.backends import cutlass
        counts = {}
        ctx = Context(None, {}, {"bf16_split_k":[1,4,8]}, lambda *a, **k: None)
        op = dict(self.op, precision="BF16")
        def bind(op, cfg, ctx, so):
            self.assertTrue(cfg["parallel"])
            def query(args, scratch, out, mode):
                self.assertEqual(mode, 2)
                out.value = 4 * op["m"] * op["n"] * (cfg["split"] - 1)
            return query
        with patch.object(cutlass, "_binder", bind):
            cutlass._query_splits(op, {"kernel":"test", "split":1}, ctx, None, (), counts, "column")
        self.assertEqual(counts, {4:3, 8:7})

    def test_collective_parallel_requires_one_exact_binding_per_split(self):
        from l1_autotune.backends import cutlass
        op = dict(self.op, precision="FP8")
        ctx = Context(None, {}, {"fp8_split_k": [1, 2, 4]}, None)
        counts = {}
        cfg = dict(kernel="cutlass3x_test", split=1, swizzle=1)
        def bind(op, candidate, ctx, so):
            def query(args, scratch, size, mode):
                self.assertTrue(candidate["parallel"])
                self.assertEqual(mode, 1)
                if candidate["swizzle"] == 1 or candidate["split"] == 4:
                    raise cutlass.Unsupported("Manifest binding status -4")
            return query
        with patch.object(cutlass, "_binder", bind):
            cutlass._query_splits(op, cfg, ctx, None, (), counts, "row")
            self.assertEqual(counts, {2: None, 4: None})
            cutlass._query_splits(op, dict(cfg, swizzle=2), ctx, None, (), counts, "row")
        self.assertEqual(counts, {2: 2, 4: None})
        serial = ["--split_k_mode=serial", "--split_k_slices=1,2,4"]
        self.assertEqual(cutlass._parallel_args(serial, counts), serial)

    def test_stronger_alignment_preserves_recipe_and_role(self):
        op = dict(self.op, inputs=[dict(alignment=64, stride=[8,1])])
        table = object.__new__(runtime.Table)
        key = binding_key(op, "q")
        impl = dict(backend="cutlass", config={}, sha256={}, workspace=0)
        table.entries = {key: dict(role="q", contract=op, implementation=impl, id=runtime.identity(impl))}
        table.bound, table.ctx = {}, None
        with patch.object(runtime, "Bound", side_effect=lambda op, *a: op):
            for align in (64, 128, 256):
                stronger = dict(op, inputs=[dict(alignment=align, stride=[8,1])])
                self.assertEqual(table.bind(stronger, "q"), op)
            for align, stride, role in [(32,[8,1],"q"),(128,[8,1],"o"),(256,[1,8],"q")]:
                with self.assertRaises(KeyError):
                    table.bind(dict(op, inputs=[dict(alignment=align,stride=stride)]), role)

    def test_error_contract_preserves_thresholds(self):
        from l1_autotune.evaluation.numerics import error_contract
        policy = self.cfg["measurement"]
        for p in ("INT4", "INT8"):
            self.assertEqual(error_contract(dict(self.op, precision=p), policy)["relative_l2"], 0)
        for p in ("BF16", "FP8", "NVFP4"):
            self.assertEqual(error_contract(dict(self.op, precision=p), policy)["peak"], policy["peak"])
        self.assertEqual(error_contract(dict(self.op, family="pack"), policy)["output"], "exact_bytes")

    def test_dual_limits_follow_error_for_every_float_and_tool(self):
        limits = self.cfg["measurement"]
        for precision in ("BF16", "FP8", "NVFP4"):
            for backend in ("cutlass", "cublaslt", "triton"):
                with self.subTest(precision=precision, backend=backend):
                    exports = {i: dict(backend=backend, config={"fast_accum": precision == "FP8" and i == "a"},
                                       id=i) for i in "ab"}
                    q = qualification.Qualifier("k", dict(self.op, precision=precision),
                                                Context(None, {}, {}, None), [["a", "b"]], exports, limits)
                    calls = []
                    def check(uid, _):
                        calls.append(uid)
                        return dict(relative_l2=.00045, peak=.001 if uid == "a" else .0009)
                    with patch.object(qualification, "Bound", side_effect=lambda op, data, ctx: data["id"]):
                        q.check(SimpleNamespace(check=check), (), "q", 0)
                    self.assertEqual(q.nominees(), {"loose": ["a"], "strict": ["a" if precision == "BF16" else "b"]})
                    self.assertEqual(calls, ["a"] if precision == "BF16" else ["a", "b"])

    def test_integer_profiles_share_exact_check_and_backfill(self):
        for precision in ("INT8", "INT4"):
            exports = {i: dict(backend="cutlass", config={}, id=i) for i in "ab"}
            q = qualification.Qualifier("k", dict(self.op, precision=precision), Context(None, {}, {}, None),
                                        [["a", "b"]], exports, self.cfg["measurement"])
            calls = []
            def check(uid, _):
                calls.append(uid)
                if uid == "a":
                    raise ValueError("integer mismatch")
                return dict(relative_l2=0, peak=0)
            with patch.object(qualification, "Bound", side_effect=lambda op, data, ctx: data["id"]), \
                    patch.object(qualification, "append"):
                q.check(SimpleNamespace(check=check), (), "q", 0)
            self.assertEqual(q.nominees(), {"loose": ["b"], "strict": ["b"]})
            self.assertEqual(calls, ["a", "b"])

    def test_fp8_two_cursors_share_checks_and_promote_next_loose(self):
        exports = {i: dict(backend="triton", config={}, id=i) for i in "abc"}
        q = qualification.Qualifier("k", self.op, Context(None, {}, {}, None), [list(exports)], exports, self.cfg["measurement"])
        calls = []
        def check(i, layer):
            calls.append((i, layer))
            if i == "a" and layer == 1:
                raise ValueError("bad")
            return dict(relative_l2=.002 if i in "ab" else .0001, peak=.0002)
        with patch.object(qualification, "Bound", side_effect=lambda op, data, ctx: data["id"]), patch.object(qualification, "append"):
            for layer, loose in enumerate("ab"):
                q.check(SimpleNamespace(check=check), layer, f"layers.{layer}.q", 0)
                self.assertEqual(q.nominees(), {"strict": ["c"], "loose": [loose]})
            self.assertEqual(calls.count(("a", 0)), 1)
            self.assertEqual(len(q.checked["b"]), 1)
            self.assertEqual(len(q.checked["c"]), 2)
            q.checked.clear()
            for layer in range(2):
                q.check(SimpleNamespace(check=check), layer, f"layers.{layer}.q", 0)
            self.assertEqual(len(q.checked["b"]), 2)
            self.assertEqual(calls.count(("c", 1)), 1)

    def test_budget_exhaustion_keeps_only_checked_candidates(self):
        exports = {i: dict(backend="cutlass", config={}, id=i) for i in "ab"}
        q = qualification.Qualifier("k", self.op, Context(None, {}, {}, None), [list(exports)], exports, self.cfg["measurement"])
        q.deadline = 1
        with patch.object(qualification, "monotonic", side_effect=[0, 2]), patch.object(qualification, "Bound"), \
                patch.object(qualification, "append") as record:
            q.check(SimpleNamespace(check=lambda *_: dict(relative_l2=.001, peak=.001)), (), "q", 0)
        self.assertEqual(list(q.checked), ["a"])
        self.assertEqual(record.call_args.args[1], "budget_exhausted")

    def test_evt_uses_frontend_from_selected_source(self):
        from l1_autotune.backends import cutlass_evt
        from pathlib import Path
        with patch.dict("os.environ", L1_CUTLASS="chosen"), \
                patch.object(cutlass_evt, "cutlass", return_value=Path("chosen")), \
                patch.object(Path, "is_file", lambda p: p.parent.name == "cutlass"):
            self.assertEqual(cutlass_evt._package(), "cutlass")

    def test_replay_reports_drift_once_without_promoting_another_candidate(self):
        from l1_autotune.evaluation import reselect as contest
        self.cfg["measurement"].update(replay=7, drift=.2)
        group = SimpleNamespace(op=dict(self.op, phase="prefill"), samples={"q": ()})
        comparison = dict(finalists={"winner": {}, "other": {}}, input="q",
                          selection={"selected": "winner", "status": "strict_winner"},
                          timing={"samples_ms": {"winner": [1.] * 21}})
        with patch.object(contest, "Bound"), patch.object(contest, "Reference"), patch.object(contest, "Timer") as timer, \
                patch.object(contest, "capture") as capture, patch.object(contest, "append") as ledger:
            timer.return_value.measure.return_value = {"samples_ms": {"winner": [1.3225] * 7}}
            contest.replay(None, dict(config=self.cfg, environment={"device": {}}), "q", group, comparison)
            timer.return_value.measure.assert_called_once_with({"winner": capture.return_value}, "replay")
            self.assertEqual(ledger.call_args.kwargs["performance"], "unstable")
            self.assertTrue(ledger.call_args.kwargs["executable"])
            ledger.assert_called_once()

    def test_bridge_flags_reads_fp8_types_h_and_tile_description_cluster(self):
        from pathlib import Path
        import tempfile
        from l1_autotune.backends import cutlass_catalog
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = root / "tools/library/include/cutlass/library"
            inc.mkdir(parents=True)
            (root / "include").mkdir()
            (root / "tools/util/include").mkdir(parents=True)
            # Mirror the CUTLASS header layout used by the catalog.
            # library.h has arguments, descriptions.h has TileDescription, types.h has NumericTypeID::kFE4M3.
            (inc / "library.h").write_text("struct GemmUniversalArguments { int split_k_slices; };\n")
            (inc / "descriptions.h").write_text("struct TileDescription { GemmCoord cluster_shape; };\n")
            (inc / "types.h").write_text("enum class NumericTypeID { kFE4M3 };\n")
            with patch.object(cutlass_catalog, "cutlass", return_value=root):
                flags = cutlass_catalog.bridge_flags()
        self.assertIn("-DHAS_FE4M3", flags)
        self.assertIn("-DHAS_TD_CLUSTER", flags)
        self.assertIn("-DHAS_STREAM_K", flags)
        self.assertNotIn("-DHAS_CLUSTER", flags)

        raw_inv = (
            b"cutlass3x_sm100_gemm_2sm\t128\t128\t-\tFP8:row\t64\t6\t4,1,1\t128,128,32\t2,1,1\n"
            b"cutlass_fp8\t128\t128\tFP8\tFP8:row\t64\t3\t2,2,1\t16,8,32\t1,1,1\n"
            b"cutlass3x_sm100_gemm_dyn\t128\t128\t-\t*:*\t64\t4\t4,1,1\t128,128,32\t0,0,1\n"
            b"cutlass_bf16\t64\t128\tBF16\tBF16:column\t32\t3\t2,2,1\t16,8,16\t1,1,1\n"
        )
        ctx = Context(Path("."), {}, {}, lambda *a, **k: None)
        with patch.object(cutlass_catalog.C, "CDLL"), \
                patch.object(cutlass_catalog, "function", return_value=lambda: raw_inv):
            _, _, par, desc = cutlass_catalog.inventory(ctx, "x.so", "BF16", descriptors=True)
            _, _, fp8 = cutlass_catalog.inventory(ctx, "x.so", "FP8")
        self.assertEqual(par, {"cutlass_bf16"})
        self.assertEqual(fp8, {"cutlass_fp8"})
        self.assertEqual(desc["cutlass3x_sm100_gemm_2sm"]["precision"], "FP8")
        self.assertEqual(desc["cutlass3x_sm100_gemm_2sm"]["raw_cluster"], [2, 1, 1])
        self.assertEqual(desc["cutlass3x_sm100_gemm_dyn"]["raw_cluster"], [0, 0, 1])
        self.assertEqual(desc["cutlass3x_sm100_gemm_dyn"]["precision"], "*")

    def test_cluster_aware_runtime_and_compile_swizzle_dedup(self):
        from l1_autotune.backends import cutlass
        opts = self.cfg["tools"]["cutlass"]
        decode = dict(precision="FP8", family="matrix", phase="decode", m=1, n=4096, k=4096,
                      allow_fp8_fast_accum=True)
        prefill = dict(decode, phase="prefill", m=2048)
        one_cta = dict(tile=[128, 128, 64], raw_cluster=[1, 1, 1])
        two_cta = dict(tile=[128, 128, 64], raw_cluster=[2, 1, 1])
        dyn_cta = dict(tile=[128, 128, 64], raw_cluster=[0, 0, 1])
        self.assertEqual(cutlass._effective_runtime_axes(decode, "row", opts, "cutlass3x_1sm", one_cta),
                         ([1], ["heuristic"]))
        self.assertEqual(cutlass._effective_runtime_axes(prefill, "row", opts, "cutlass3x_1sm", one_cta),
                         ([1, 2, 4, 8], ["heuristic", "along_m", "along_n"]))
        # Multi-CTA (2x1) and dynamic (0x0x1) clusters round the CTA grid and must NOT collapse swizzle 1 and 2.
        self.assertEqual(cutlass._effective_runtime_axes(decode, "row", opts, "cutlass3x_cluster", two_cta),
                         ([1, 2, 4, 8], ["heuristic", "along_m", "along_n"]))
        self.assertEqual(cutlass._effective_runtime_axes(decode, "row", opts, "cutlass3x_dyn", dyn_cta),
                         ([1, 2, 4, 8], ["heuristic", "along_m", "along_n"]))
        self.assertEqual(cutlass._effective_runtime_axes(decode, "row", opts, "cutlass3x_unk", {"tile": [128, 128, 64]}),
                         ([1, 2, 4, 8], ["heuristic", "along_m", "along_n"]))

        # IdentityN dedup requires catalog origin and a 1x1x1 cluster.
        narrow = dict(prefill, n=512)  # ceil(512 / 256) = 2 tiles -> Identity2/4/8 all map to width 2.
        base = "cutlass_tensorop_s16832gemm_e4m3_128x256_64x3_tn_align16"
        catalog = {base: dict(swizzle="Identity8", variant=False, origin=base, runtime_axes=[])}
        descriptors = {base: dict(tile=[128, 256, 64], stages=3, precision="FP8", order="row", raw_cluster=[1, 1, 1]),
                       "uncataloged_id4": dict(tile=[128, 256, 64], stages=3, precision="FP8", order="row", raw_cluster=[1, 1, 1]),
                       "other_bf16": dict(tile=[128, 128, 32], stages=3, precision="BF16", order="row", raw_cluster=[1, 1, 1])}
        for w in (1, 2, 4):
            v = base.replace("cutlass_", f"cutlass_identity{w}_")
            catalog[v] = dict(swizzle=f"Identity{w}", variant=True, origin=base, runtime_axes=[])
            descriptors[v] = dict(tile=[128, 256, 64], stages=3, precision="FP8", order="row", raw_cluster=[1, 1, 1])
        all_fp8 = set(catalog) | {"uncataloged_id4"}
        kept_row, pruned_row = cutlass._dedup_compile_swizzle(narrow, "row", all_fp8, catalog, descriptors)
        self.assertEqual(pruned_row, 2)
        self.assertEqual(kept_row, {base, base.replace("cutlass_", "cutlass_identity1_"), "uncataloged_id4"})
        # The column adapter transposes the CLI problem back to the original N.
        kept_col, pruned_col = cutlass._dedup_compile_swizzle(decode, "column", set(catalog), catalog, descriptors)
        self.assertEqual((len(kept_col), pruned_col), (4, 0))

        self.assertEqual(cutlass._dedup_compile_swizzle(narrow, "column", set(catalog), catalog, descriptors)[1], 2)
        self.assertEqual(cutlass._dedup_compile_swizzle(dict(decode, m=1), "direct_column",
                                                        set(catalog), catalog, descriptors)[1], 3)
        # Additional Identity variants are single-slice only.
        int8_narrow = dict(precision="INT8", family="matrix", phase="prefill", m=2048, n=512, k=4096)
        base_i8 = "cutlass_tensorop_s16832gemm_s8_128x256_64x3_tn_align16"
        id2_i8 = base_i8.replace("cutlass_", "cutlass_identity2_")
        cat_i8 = {base_i8: dict(swizzle="Identity8", variant=False, origin=base_i8, runtime_axes=[]),
                  id2_i8: dict(swizzle="Identity2", variant=True, origin=base_i8, runtime_axes=[])}
        desc_i8 = {base_i8: dict(tile=[128, 256, 64], stages=3, precision="INT8", order="row", raw_cluster=[1, 1, 1]),
                   id2_i8: dict(tile=[128, 256, 64], stages=3, precision="INT8", order="row", raw_cluster=[1, 1, 1])}
        opts = dict(opts, schedule_extensions=True)  # Historical opt-in catalog.
        p_ctx = Context(None, {}, opts, lambda *a, **k: None, {})
        calls_i8 = list(profile_groups(int8_narrow, opts, {base_i8, id2_i8}, cat_i8, p_ctx,
                                       parallel_ready={id2_i8}, descriptors=desc_i8))
        serial_row = [names for _, view, params, names, _ in calls_i8
                      if view == "row" and "--split_k_mode=parallel" not in params]
        parallel_row = [names for _, view, params, names, _ in calls_i8
                        if view == "row" and "--split_k_mode=parallel" in params]
        self.assertEqual(serial_row, [{base_i8}])
        self.assertEqual(parallel_row, [])

    def test_workspace_flag_and_both_phases_use_joint_short_rank(self):
        from l1_autotune.backends import cutlass
        from l1_autotune.evaluation import contest
        self.assertEqual(cutlass._workspace_flag({}), [])
        self.assertEqual(cutlass._workspace_flag({"profiler_workspace_count": 1}), ["--workspace-count=1"])
        a = runtime.freeze(Candidate("cutlass", "upstream", {"kernel": "a"}), None)
        b = runtime.freeze(Candidate("cutlass", "upstream", {"kernel": "b"}), None)
        c = runtime.freeze(Candidate("cutlass", "upstream", {"kernel": "c"}), None)
        for phase in ("prefill", "decode"):
            group = SimpleNamespace(op=dict(family="matrix", phase=phase), samples={"q/1": ()})
            batch = dict(key="query", implementations=[a, b, a, c])
            samples = {runtime.identity(x): [v]*5 for x, v in [(a, 3), (b, 2), (c, 1)]}
            with patch.object(contest, "discover", return_value=batch), \
                    patch.object(contest, "remaining_budget", return_value=1), \
                    patch.object(contest, "short_trials", return_value=dict(samples_ms=samples)) as trials, \
                    patch.object(contest, "append", side_effect=lambda root, ev, **kw: kw):
                result = contest.compete(None, dict(config=dict(tools={"cutlass": {}})), {"query": batch}, "k", group)
                self.assertEqual(result["ranks"], [list(map(runtime.identity, (c, b, a)))])
                self.assertEqual(len(trials.call_args.args[-2]), 3)

    def test_joint_slots_share_calls_and_refill_both_profiles(self):
        exports = {i: dict(backend="cutlass", id=i) for i in "abcd"}
        q = qualification.Qualifier("k", self.op, Context(None, {}, {}, None), [list(exports)], exports,
                                    self.cfg["measurement"], short={"strict": list("bcd")})
        def check(i, step):
            if i == "b" and step:
                raise ValueError("failed")
            return dict(relative_l2=.002 if i == "a" else .0001, peak=.0002)
        with patch.object(qualification, "Bound", side_effect=lambda op, data, ctx: data["id"]), patch.object(qualification, "append"):
            for step in range(2):
                q.check(SimpleNamespace(check=check), step, "q", step)
        self.assertEqual(q.nominees(), {"loose": ["a", "c"], "strict": ["c", "d"]})
        self.assertEqual(len(q.checked["d"]), 1)

    def test_single_finalist_always_gets_formal_measurement(self):
        from l1_autotune.evaluation import contest
        item = {"backend": "cutlass"}
        op = dict(self.op, phase="decode")
        score = dict(relative_l2=0., peak=0.)
        group = SimpleNamespace(op=op, samples={"q": ()}, calls=[["q", 1]], numeric={"a": [score]},
                                nominees={"strict": ["a"], "loose": ["a"]}, tested={"cutlass": 1})
        with patch.object(contest, "Bound"), patch.object(contest, "capture"), patch.object(contest, "Timer") as timer, \
                patch.object(contest, "append", side_effect=lambda root, event, **kw: kw):
            timer.return_value.measure.return_value = dict(samples_ms={"a": [1.] * 21})
            result = contest.formal(None, dict(config=self.cfg, environment={"device": {}}), "q", group, {"a": item})
        self.assertEqual(timer.return_value.measure.call_args.args[1], "formal")
        self.assertEqual(result["strict_selection"]["selected"], "a")
        self.assertEqual(result["selection"], result["strict_selection"])

    def test_pre_rank_serial_split_preservation_and_full_evt_evaluation(self):
        from contextlib import nullcontext
        from pathlib import Path
        import tempfile
        from l1_autotune.backends import cutlass, cutlass_evt
        descriptors = {f"cutlass_k{i}": dict(tile=[64 * (i + 1), 128, 64], stages=3, precision="FP8", order="column",
                                             warp_count=[2, 2, 1], instruction=[16, 8, 32], raw_cluster=[1, 1, 1],
                                             cluster=[1, 1, 1, 1, 1, 1])
                       for i in range(3)}
        calls = [("gemm", "column", ["--split_k_mode=serial", "--split_k_slices=1"], set(descriptors), "P0")]
        nvmmh_events = []
        ctx = Context(None, {}, {"nvmmh": True}, lambda e, **kw: nvmmh_events.append((e, kw)))

        def fake_nvmmh_query(op_, prec_, route_, entries):
            ests = {nvmmh.estimate_key(c, f): 10.0 + idx for idx, (c, f) in enumerate(entries)}
            return "SUCCESS", [(192, 128, 64, 3, 1)], ests, {}

        with patch.object(nvmmh, "version", return_value="test"), \
                patch.object(nvmmh, "_query", side_effect=fake_nvmmh_query):
            ranks = cutlass._pre_rank(self.op, ctx, calls, {}, descriptors)
        batched = list(cutlass._batches(calls, 1, ranks))
        self.assertEqual([next(iter(names)) for _, _, _, names, _ in batched],
                         ["cutlass_k0", "cutlass_k1", "cutlass_k2"])
        ev_data = nvmmh_events[-1][1]
        self.assertEqual(set(ev_data["estimate_keys"]), set(descriptors))
        # Post-Profiler runtime/deployment metadata must NOT break estimate_key linkage or mutate execution config.
        exported_cfg = dict(kernel="cutlass_k0", transpose=True, output_order="column", fast_accum=False,
                            split=1, parallel=False, stream_k=False, swizzle=1, raster="heuristic",
                            tile=[64, 128, 64], stages=3, cluster=[1, 1, 1, 1, 1, 1],
                            warp_count=[2, 2, 1], instruction=[16, 8, 32],
                            level="P0", library_sha256="abc", dependencies={"libx.so": "1"},
                            schedule_variant=False, embedded=True, effective_split=1)
        self.assertEqual(nvmmh.estimate_key(exported_cfg, exported_cfg["split"]),
                         ev_data["estimate_keys"]["cutlass_k0"])
        self.assertIn(nvmmh.estimate_key(exported_cfg, 1), ev_data["estimates_us"])

        # Parallel Split-K query failure (eff is None) must NOT prune serial Split-K slices;
        # only proven duplicate positive effective split counts are deduplicated.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe, lib = root / "cutlass_profiler", root / "libcutlass.so"
            exe.write_bytes(b"exe")
            lib.write_bytes(b"lib")
            sha = cutlass.file_hash(lib)
            info = dict(library_sha256=sha, profiler_sha256=cutlass.file_hash(exe), dependencies={}, schedules={})
            op = dict(precision="FP8", family="matrix", phase="prefill", m=2048, n=4096, k=4096,
                      workspace=1 << 26, allow_fp8_fast_accum=False)
            inv = ({"cutlass_unk", "cutlass_dup"}, [(128, 128)], set(), {
                "cutlass_unk": dict(tile=[128, 128, 64], stages=3, precision="FP8", order="row", raw_cluster=[1, 1, 1]),
                "cutlass_dup": dict(tile=[128, 128, 64], stages=3, precision="FP8", order="row", raw_cluster=[1, 1, 1]),
            })
            invocations = []

            def fake_query(op_, cfg_, ctx_, so_, args_, counts, view_):
                if cfg_["kernel"] == "cutlass_unk":
                    counts.update({2: None, 4: None})
                else:
                    counts.update({2: 2, 4: 2})

            def fake_run(cmd, **kw):
                out_arg = next(a.split("=", 1)[1] for a in cmd if a.startswith("--output="))
                k_arg = next((a.split("=", 1)[1] for a in cmd if a.startswith("--kernels=")), "cutlass_dup,cutlass_unk")
                s_arg = next(a.split("=", 1)[1] for a in cmd if a.startswith("--split_k_slices="))
                kernels = k_arg.split(",")
                invocations.append((int(s_arg), set(kernels)))
                rows = ["Provider,OperationKind,Operation,Status,Disposition,Runtime,m,n,k,A,B,C,D,alpha,beta,split_k_mode,split_k_slices,batch_count,gemm_kind,accum,cta_m,cta_n,cta_k,stages"]
                for kname in kernels:
                    rows.append(f"CUTLASS,gemm,{kname},Success,Not_verified,0.1,2048,4096,4096,fe4m3:row,fe4m3:column,f32:row,f32:row,1,0,serial,{s_arg},1,universal,f32,128,128,64,3")
                Path(out_arg + ".gemm.csv").write_text("\n".join(rows) + "\n")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            p_ctx = Context(root, {"sms": 20}, {"nvmmh": False, "fp8_split_k": [1, 2, 4], "timeout_s": 10},
                            lambda *a, **k: None, info)
            with patch.object(cutlass, "inventory", return_value=inv), \
                    patch.object(cutlass, "requests", return_value=[("gemm", "row", ["--split_k_mode=serial", "--split_k_slices=1,2,4"])]), \
                    patch.object(cutlass, "_query_splits", side_effect=fake_query), \
                    patch.object(cutlass, "_binder", return_value=lambda *a: None), \
                    patch.object(cutlass.subprocess, "run", side_effect=fake_run):
                yielded = list(cutlass._profile(op, (), p_ctx, info, exe, lib, "libcutlass.so", sha, {}))
            self.assertEqual(invocations, [(1, {"cutlass_unk", "cutlass_dup"}),
                                           (2, {"cutlass_unk", "cutlass_dup"}),
                                           (4, {"cutlass_unk"})])
            self.assertEqual(len(yielded), 5)

        # EVT compiles in parallel and evaluates ALL templates without permanent early stopping.
        with tempfile.TemporaryDirectory() as tmp:
            evt_ctx = Context(Path(tmp), {"sms": 20}, {"build_jobs": 2}, lambda *a, **k: None)
            op = dict(self.op, path="fused_bf16", workspace=1 << 20)
            sources = [(f"src{i}", dict(origin=f"cutlass_k{i}", fast_accum=False, stream_k=False, collective=False,
                                        generated_sha256=f"h{i}", tile=[128, 128, 64], stages=3))
                       for i in range(6)]
            times = iter([0.10, 0.11, 0.25, 0.30, 0.40, 0.50])
            fake_torch = SimpleNamespace(cuda=SimpleNamespace(stream=lambda s: nullcontext(),
                                                              default_stream=lambda: None),
                                         uint8="u8", empty=lambda *a, **k: "s")
            fake_prof = SimpleNamespace(CUDAEventProfiler=lambda *a: (lambda: next(times)))
            compiled = []

            def fake_compile(c, src, key, sk):
                compiled.append(key)
                p = Path(tmp) / f"{key}.so"
                p.write_bytes(b"so")
                return p.name

            with patch.dict("sys.modules", torch=fake_torch), \
                    patch.object(cutlass_evt, "_python_source"), \
                    patch.object(cutlass_evt, "_package", return_value="cutlass"), \
                    patch.object(cutlass_evt, "import_module", return_value=fake_prof), \
                    patch.object(cutlass_evt, "_sources", return_value=sources), \
                    patch.object(nvmmh, "prioritize", return_value=sources), \
                    patch.object(cutlass_evt, "compile_binding", side_effect=fake_compile), \
                    patch.object(cutlass_evt, "binding", return_value=lambda args, scratch=None: 0 if scratch is None else "out"):
                out = list(cutlass_evt.tune(op, (1, 2, 3, 4), evt_ctx))
            self.assertEqual(len(compiled), 6)
            self.assertEqual(len(out), 6)

    def test_triton_three_layer_decorator_per_cta_scratch_and_static_driver_cluster(self):
        import inspect
        from pathlib import Path
        import tempfile
        from l1_autotune.backends import triton

        # 1) Non-callable 3-layer Autotuner -> Heuristics -> JITFunction stack (no mocking inspect.signature!).
        arg_list = ["A", "B", "C", "M", "N", "K", "stride_am", "stride_ak", "stride_bk", "stride_bn",
                    "stride_cm", "stride_cn", "acc_dtype", "fp8_fast_accum", "BLOCK_M", "BLOCK_N", "GROUP_M", "NUM_SMS"]

        class NonCallableJIT:
            arg_names = arg_list

        class NonCallableHeuristics:
            def __init__(self, fn):
                self.fn = fn
                self.arg_names = fn.arg_names

        class FakeAutotuner:
            def __init__(self, fn):
                self.fn = fn
                self.arg_names = fn.arg_names
                self.configs = [SimpleNamespace(kwargs={"BLOCK_M": 128, "BLOCK_N": 128, "GROUP_M": 8})]

        layered = FakeAutotuner(NonCallableHeuristics(NonCallableJIT()))
        with self.assertRaises(TypeError):
            inspect.signature(layered.fn)
        self.assertEqual(triton._kernel_arg_names(layered), set(arg_list))
        fake_tl = SimpleNamespace(float32="f32", int32="i32", int8="i8", bfloat16="bf16")
        with patch.dict("sys.modules", triton=SimpleNamespace(language=fake_tl), **{"triton.language": fake_tl}):
            kw = triton._matrix_kwargs(layered, dict(precision="FP8"), False, 128)
        self.assertEqual(kw, {"acc_dtype": "f32", "fp8_fast_accum": False, "NUM_SMS": 128})
        self.assertNotIn("GROUP_M", kw)

        # 2) Per-CTA scratch workspace + dual-buffer alignment counterexample (128B global, 512B profile @ 0x1100).
        import gc
        import weakref
        meta_cluster = SimpleNamespace(num_warps=4, shared=16384, num_ctas=2, cluster_dims=(2, 1, 1),
                                       global_scratch_size=1024, profile_scratch_size=0)
        layout = triton._scratch_layout((512, 1), 2, meta_cluster)
        self.assertEqual(layout["global_bytes"], 512 * 2 * 1024)
        self.assertEqual(layout["per_cta_global"], 1024)
        self.assertEqual(layout["workspace"], 1048576 + 127)

        meta_dual = SimpleNamespace(num_warps=4, shared=0, num_ctas=1, cluster_dims=(1, 1, 1),
                                    global_scratch_size=512, profile_scratch_size=512,
                                    global_scratch_align=128, profile_scratch_align=512)
        dual_layout = triton._scratch_layout((1,), 1, meta_dual)
        self.assertGreaterEqual(dual_layout["workspace"], 1280)

        # 3) Non-static TMA PTX param is rejected honestly; static cubin with cluster + scratch launches via cuLaunchKernelEx
        #    and retains a live strong reference to the scratch tensor across GC.
        with tempfile.TemporaryDirectory() as tmp:
            events = []
            ctx = Context(Path(tmp), dict(warp=32, threads=1024, smem_static=49152, smem_optin=163840, sms=20),
                          {}, lambda e, **kw: events.append((e, kw)))
            op = dict(family="matrix", precision="FP8", m=64, n=64, k=64, workspace=4 << 20,
                      allow_fp8_fast_accum=True)
            ptx_std = ".visible .entry kern(.param .u64 p0, .param .u64 p1, .param .u64 p2, .param .u64 s0, .param .u64 s1)"
            ptx_tma = ".visible .entry tma_kern(.param .align 64 .b8 d0[128], .param .u64 p2, .param .u64 s0)"
            best = SimpleNamespace(kwargs={"BLOCK_M": 64, "BLOCK_N": 64, "SPLIT_K": 1}, num_stages=3, num_warps=4)
            prog_tma = SimpleNamespace(name="tma_kern", metadata=meta_cluster, asm={"ptx": ptx_tma, "cubin": b"tma"})
            prog_cluster = SimpleNamespace(name="kern", metadata=meta_cluster, asm={"ptx": ptx_std, "cubin": b"same-cubin"})
            prog_dual = SimpleNamespace(name="kern", metadata=meta_dual, asm={"ptx": ptx_std, "cubin": b"dual-cubin"})
            fake_torch = SimpleNamespace(float32="f32", empty=lambda *a, **k: "out")
            with patch.dict("sys.modules", torch=fake_torch), \
                    patch("l1_autotune.backends.host.raw_output", return_value="out"), \
                    patch.object(triton, "_matrix_sources", return_value={"matmul.py": "h"}), \
                    patch.object(triton, "_upstream", return_value=[(prog_tma, best, (512, 1), [], "P0")]):
                self.assertEqual(list(triton.tune(dict(op, allow_fp8_fast_accum=False), ("a", "w"), ctx)), [])

            with patch.dict("sys.modules", torch=fake_torch), \
                    patch("l1_autotune.backends.host.raw_output", return_value="out"), \
                    patch.object(triton, "_matrix_sources", return_value={"matmul.py": "h"}), \
                    patch.object(triton, "_supports_fast_flag", return_value=True), \
                    patch.object(triton, "_upstream", return_value=[(prog_cluster, best, (512, 1), [], "P0")]):
                exported = list(triton.tune(op, ("a", "w"), ctx))
            self.assertEqual(len(exported), 1)
            cand = exported[0]
            self.assertEqual(cand.workspace, 1048576 + 127)
            self.assertEqual(cand.config["cluster"], [2, 1, 1])
            self.assertEqual(cand.config["global_scratch"], 1048576)
            self.assertEqual(cand.config["per_cta_global_scratch"], 1024)
            self.assertNotIn("launcher", cand.config)
            self.assertTrue(any(e == "pruning" and kw.get("duplicate_fp8_mode") for e, kw in events))

            with patch.dict("sys.modules", torch=fake_torch), \
                    patch("l1_autotune.backends.host.raw_output", return_value="out"), \
                    patch.object(triton, "_matrix_sources", return_value={"matmul.py": "h"}), \
                    patch.object(triton, "_upstream", return_value=[(prog_dual, best, (1,), [], "P0")]):
                dual_cand, = triton.tune(dict(op, allow_fp8_fast_accum=False), ("a", "w"), ctx)

            ex_calls = []
            std_calls = []

            class FakeDriver:
                def cuModuleLoad(self, mod, path): return 0
                def cuModuleGetFunction(self, fn, mod, name): return 0
                def cuModuleUnload(self, mod): return 0
                def cuFuncSetAttribute(self, fn, attr, val): return 0
                def cuLaunchKernel(self, *args):
                    std_calls.append(args)
                    return 0
                def cuLaunchKernelEx(self, lcfg_ptr, fn, params, extra):
                    cfg_struct = lcfg_ptr._obj
                    attr_struct = triton._LaunchAttr.from_address(cfg_struct.attrs)
                    ex_calls.append(((cfg_struct.gx, cfg_struct.gy, cfg_struct.gz),
                                     (attr_struct.id, attr_struct.cx, attr_struct.cy, attr_struct.cz)))
                    return 0

            class FakeBuf:
                def __init__(self, ptr): self._ptr = ptr
                def data_ptr(self): return self._ptr

            allocated_refs = []

            def alloc_at_0x1100(*a, **k):
                buf = FakeBuf(0x1100)
                allocated_refs.append(weakref.ref(buf))
                return buf

            fake_torch2 = SimpleNamespace(uint8="u8", float32="f32", empty=alloc_at_0x1100)
            with patch.dict("sys.modules", torch=fake_torch2), \
                    patch("l1_autotune.backends.host.raw_output", return_value=FakeBuf(8192)), \
                    patch.object(triton, "driver", return_value=FakeDriver()), \
                    patch.object(triton, "function", side_effect=lambda lib, name, *sig: getattr(lib, name)), \
                    patch.object(triton, "stream", return_value=0):
                runner = triton.load(op, cand, ctx)
                dual_runner = triton.load(op, dual_cand, ctx)
                gc.collect()
                self.assertIsNotNone(allocated_refs[0]())
                self.assertIs(runner.workspace, allocated_refs[0]())
                self.assertIsNotNone(allocated_refs[1]())
                self.assertIs(dual_runner.workspace, allocated_refs[1]())
                runner(FakeBuf(1024), FakeBuf(2048))
                dual_runner(FakeBuf(1024), FakeBuf(2048))
            self.assertEqual(ex_calls, [((1024, 1, 1), (4, 2, 1, 1))])
            self.assertEqual(len(std_calls), 1)
