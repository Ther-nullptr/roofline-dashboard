"""Offline contract and evidence checks. No device emulation or model packages."""
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from l1_autotune import policy, records
from l1_autotune.backends import cublaslt, triton
from l1_autotune.evaluation.numerics import strict_policy
from l1_autotune.backends import Context, Unsupported, check_route
from l1_autotune.backends.cutlass import nomination, profile_groups, parse
from l1_autotune.contracts import DEFAULT, blocks, contract, physical, read_config, digest
from l1_autotune.discovery import discovery_key
from l1_autotune.evaluation import audit
from l1_autotune.evaluation.numerics import check_evidence


class Extensions(unittest.TestCase):
    def setUp(self):
        self.cfg = read_config()
        self.op = contract("FP8", "prefill", "matrix", 32, 128, 256, (), 65536,
                           allow_fp8_fast_accum=True)

    def test_search_modes_are_explicit_and_policy_only_narrows(self):
        extended = read_config(search="guided_extended")
        self.assertEqual(self.cfg["search"], "native")
        for name, flag in (("triton", "expand_configs"), ("cublaslt", "custom_find"),
                           ("cutlass", "schedule_extensions")):
            self.assertTrue(extended["tools"][name][flag])
            with self.assertRaisesRegex(ValueError, flag):
                policy.apply(self.cfg, {"tools": {name: {flag: True}}})
        self.assertEqual(extended["tools"]["cutlass"]["stream_k_splits"],
                         self.cfg["tools"]["cutlass"]["stream_k_splits"])
        self.assertTrue({3, 6, 12, 24} <= set(extended["tools"]["cutlass"]["fp8_split_k"]))
        off = policy.apply(extended, {"tools": {"triton": {"fast_accum": "off"}, "cutlass": {}}})
        self.assertTrue(off["allow_fp8_fast_accum"])
        self.assertNotIn("fast_accum", off["tools"]["cutlass"])
        with self.assertRaisesRegex(ValueError, "FastAccum"):
            check_route(self.op, "triton", "upstream", {"fast_accum": True}, off["tools"]["triton"])

    def test_triton_group_dedup_split_contract_and_hooks(self):
        def config(split):
            return SimpleNamespace(kwargs=dict(BLOCK_M=16, BLOCK_N=32, BLOCK_K=32, SPLIT_K=split),
                                   num_warps=2, num_stages=3, pre_hook=object() if split > 1 else None)
        single, split = config(1), config(4)
        def space(op):
            return list(triton._expanded_configs([single, split], [single], op))
        choices = space(dict(self.op, m=1))
        self.assertEqual([c.kwargs["SPLIT_K"] for c in choices], [1, 4])
        self.assertIs(choices[-1].pre_hook, split.pre_hook)
        self.assertNotIn("GROUP_M", single.kwargs)
        self.assertEqual(len(space(dict(self.op, m=2048))), 6)
        self.assertEqual(len(space(dict(self.op, m=1, k=64))), 1)
        kept = list(triton._expanded_configs([single, split], [single, split], dict(self.op, m=1)))
        self.assertEqual([c.kwargs["SPLIT_K"] for c in kept], [1, 4])
        self.assertIs(kept[-1].pre_hook, split.pre_hook)
        for precision, expected in (("BF16", 1), ("INT8", 2)):
            self.assertEqual(len(space(contract(precision, "decode", "matrix", 1, 128, 256, (), 0))), expected)

    def test_lt_filtered_rows_keep_original_rank_and_skip_rejected_combinations(self):
        from unittest.mock import Mock
        plan = Mock(version=1)
        plan.algorithm.return_value = (dict(token="a", attributes=[], swizzle=0), 0)
        def recommend(*args):
            args[-1]._obj.value = 4
            return 0
        plan.recommend.side_effect = recommend
        plan.counts.return_value = dict(count=4, accepted=1, duplicates=1, workspace_exceeded=1,
                                        reduction_rejected=0, rejected_by_status={"15": 1})
        ctx = Context(Path(), {}, {}, Mock(), {"version": 1})
        torch = Mock(cuda=Mock(mem_get_info=lambda: (100000, 100000)))
        op = dict(self.op, slabs=1, inputs=[{"alignment": 256}]*2)
        with patch.dict("sys.modules", torch=torch), patch.object(cublaslt, "build", return_value="test.so"), \
                patch.object(cublaslt, "Plan", return_value=plan), patch.object(cublaslt, "function", return_value=lambda *_: 3):
            rows = list(cublaslt._recommend(op, (), ctx, False))
        plan.launch.assert_not_called()
        plan.algorithm.assert_called_once_with(0)
        self.assertEqual([(r.source, r.profiler_ms) for r in rows], [("upstream", None)])
        self.assertEqual([c.args[0] for c in ctx.record.call_args_list], ["heuristic", "recommended"])
        self.assertEqual(ctx.record.call_args.kwargs["rank"], 3)

    def test_lt_requires_explicit_hint_on_the_current_query(self):
        callbacks, masks = [], []
        def register(cb):
            callbacks.append(cb)
            return 0
        def mask(value):
            masks.append(value)
            return 0
        def recommend(name, msg, rc):
            callbacks[-1](3, name, msg)
            return rc
        plan = SimpleNamespace(lib=None, recommend=recommend)
        query = b"cublasLtMatmulAlgoGetHeuristic"
        hint = b"Fast accumulation attribute has no effect on the current GPU"
        with patch.object(cublaslt, "WORKER_HINTS", True), patch.dict("os.environ", {}, clear=True):
            for name, msg, status, ignored in [(query, hint, 0, True), (query, hint, 15, False),
                                                (query, b"other", 0, False), (b"AlgoCheck", hint, 0, False)]:
                with patch.object(cublaslt, "function", side_effect=[register, mask]):
                    self.assertEqual(cublaslt._request(plan, (name, msg, status), True), (status, ignored))
                    self.assertEqual(masks[-2:], [4, 0])
                    self.assertIsNone(callbacks[-1])
            plan.recommend = lambda: 0
            with patch.dict("os.environ", CUBLASLT_LOG_LEVEL="3"), patch.object(cublaslt, "function") as fn:
                self.assertEqual(cublaslt._request(plan, (), True), (0, False))
                fn.assert_not_called()

    def test_lt_merge_only_proven_equivalents(self):
        cfg = dict(token="same", version=1)
        modes = cublaslt._Accumulation()
        modes.expanded_budget = 512
        self.assertFalse(modes.duplicate(False, "heuristic", cfg, 8))
        self.assertFalse(modes.duplicate(True, "heuristic", cfg, 8))
        self.assertFalse(modes.reuse_expansion(512))
        modes.ignored = True
        self.assertTrue(modes.reuse_expansion(512))
        self.assertFalse(modes.reuse_expansion(1024))
        self.assertTrue(modes.duplicate(True, "custom_find", cfg, 8))
        self.assertFalse(modes.duplicate(True, "custom_find", cfg, 16))
        self.assertFalse(modes.duplicate(True, "custom_find", dict(cfg, version=2), 8))
        self.assertFalse(modes.duplicate(True, "heuristic", dict(cfg, token="new"), 8))
        self.assertFalse(modes.reuse_expansion(512))
        self.assertEqual(modes.merged, 1)

    def test_lt_empty_regular_keeps_fast_and_no_hint_keeps_both(self):
        from unittest.mock import Mock
        ctx = Context(Path(), {}, {"custom_find": True}, Mock())
        op = dict(self.op, slabs=1, inputs=[{"alignment": 256}]*2)
        def ids(obj, capacity, buf, n):
            buf[0] = 1
            n._obj.value = 1
            return 0
        def fn(lib, name, *types):
            return ids if name == "lt_ids" else lambda obj, index: index
        torch = Mock(cuda=Mock(mem_get_info=lambda: (100000, 100000)))
        for off, ignored, expected, expansions in [(0, True, [True], 2), (1, False, [False, True], 2),
                                                    (1, True, [False], 1)]:
            plan = Mock(version=1)
            plan.counts.side_effect = [dict(accepted=off), dict(accepted=1)]
            plan.algorithm.side_effect = lambda i: (dict(version=1, token="same", attributes=[], swizzle=0), 0)
            with patch.dict("sys.modules", torch=torch), patch.object(cublaslt, "build", return_value="test.so"), \
                    patch.object(cublaslt, "Plan", return_value=plan), patch.object(cublaslt, "function", fn), \
                    patch.object(cublaslt, "_request", side_effect=[(0, False), (0, ignored)]), \
                    patch.object(cublaslt, "_expand", return_value=[]) as expand:
                rows = list(cublaslt.tune(op, (), ctx))
            self.assertEqual([r.config.get("fast_accum", False) for r in rows], expected)
            self.assertEqual(expand.call_count, expansions)
            self.assertEqual(ctx.record.call_args.kwargs["reused_expansion"], expansions == 1)

    def test_lt_counts_distinguish_reduction_and_status_codes(self):
        def totals(obj, values, error):
            values[:] = 12, 1, 2
            error(-2, 1)
            error(15, 5)
            error(7, 2)
            return 1
        with patch.object(cublaslt, "function", return_value=totals):
            counts = cublaslt.Plan.counts(SimpleNamespace(lib=None, obj=None))
        self.assertEqual(counts, dict(count=12, accepted=1, duplicates=1, workspace_exceeded=2,
                                     reduction_rejected=1, rejected_by_status={"15": 5, "7": 2}))

    def test_lt_aggregate_and_archived_rejections(self):
        rows = [dict(event="lt_combinations", key="a", backend="cublaslt", status=0, count=1000003,
                     duplicates=1, accepted=1, workspace_exceeded=1, reduction_rejected=0,
                     rejected_by_status={"15": 1000000}),
                dict(event="rejected", key="a", backend="cublaslt", rank=0)]
        with patch.object(audit, "rows", return_value=rows):
            stats = audit._tool_stats(None, {}, {}, False, False)[0]["a"]
            self.assertEqual(stats["rejected_algorithms"], 1000002)
            self.assertEqual(stats["rejected_status_15"], 1000000)
            self.assertEqual(stats["duplicates"], 1)
            rows[0]["count"] += 1
            with self.assertRaisesRegex(ValueError, "counts"):
                audit._tool_stats(None, {}, {}, False, False)

    def test_lt_custom_find_with_unsupported_heuristic(self):
        ctx = Context(None, {}, {"custom_find": True}, lambda *a, **kw: None)
        plan = SimpleNamespace(obj=None, lib=None, version=1, recommend=lambda *a: 15, counts=lambda: dict(accepted=2, count=2, rejected_by_status={}))
        op = dict(self.op, slabs=1, inputs=[{"alignment": 256}]*2)
        def ids(plan, capacity, buf, n):
            buf[0] = 35
            n._obj.value = 1
            return 0
        def prepare(plan, algo, caps, limited):
            self.assertEqual(algo, 35)
            return 0
        with patch.object(cublaslt, "function", side_effect=[ids, prepare, lambda *a: 0]):
            rows = list(cublaslt._indices(plan, (), ctx, False, op, 1024))
        self.assertEqual(rows, [("custom_find", 0, 0), ("custom_find", 1, 0)])
        ctx.options.clear()
        with self.assertRaises(Unsupported):
            list(cublaslt._indices(plan, (), ctx, False, op, 1024))

    def test_lt_rotates_even_when_limited_query_fails(self):
        cfg = read_config(search="guided_extended")
        self.assertEqual(cfg["tools"]["cublaslt"]["max_checks"], 131072)
        for n in (0, True, 131073):
            with self.assertRaisesRegex(ValueError, "max_checks"):
                policy.apply(cfg, {"tools": {"cublaslt": {"max_checks": n}}})
        events, calls = [], []
        ctx = Context(None, {}, {"max_checks": 1030}, lambda event, **kw: events.append((event, kw)))
        batch = {}
        plan = SimpleNamespace(obj=None, lib=None, counts=batch.copy, checkpoint=lambda i: {"cursor": 1035})
        def prepare(obj, algo, caps, limited):
            caps._obj.value = 1
            limited._obj.value = 15 if algo == 1 else 0
            n = int(algo == 2)
            batch.update(count=n, accepted=n, rejected_by_status={})
            return 0
        def expand(obj, algo, limit):
            calls.append((algo, limit))
            n = limit if algo == 1 else 2
            batch.update(count=n, accepted=1, rejected_by_status={"15": n-1})
            return algo == 1
        with patch.object(cublaslt, "function", side_effect=[prepare, expand]):
            rows = list(cublaslt._expand(plan, [1, 2], ctx, False, float("inf")))
        self.assertEqual(calls, [(1, 515), (2, 515), (1, 513)])
        self.assertEqual(rows, [("limited", 0, 0), ("custom_find", 0, 0),
                                ("custom_find", 0, 0), ("custom_find", 0, 515)])
        first, second = (r for event, r in events if event == "lt_combinations")
        self.assertTrue(first["incomplete"])
        self.assertEqual(first["cap_errors"], 1)
        self.assertEqual(first["rejected_by_status"], {"15": 1026})
        self.assertEqual(first["cursor"], 1035)
        self.assertFalse(second["incomplete"])

    def test_custom_find_continues_at_exact_cursor_with_net_budget(self):
        from unittest.mock import Mock
        pending = dict(event="lt_combinations", fast_accum=False, algo=1, count=10, incomplete=True,
                       cursor=12, seeds="11", space="axes")
        records = [dict(event="heuristic", fast_accum=False, version=1, workspace=65536),
                   dict(event="custom_find", fast_accum=False, ids=[1, 2]),
                   pending, dict(event="lt_combinations", fast_accum=False, algo=2, count=2, incomplete=False)]
        prior = dict(implementations=[dict(config=dict(token="11", version=1), workspace=0)])
        options = dict(custom_find=True, max_checks=15, _previous=prior, _lt_records=records)
        ctx = Context(Path(), {}, options, Mock())
        plan = Mock(version=1, obj=None)
        plan.counts.return_value = dict(count=3, accepted=1, duplicates=2, rejected_by_status={})
        plan.algorithm.return_value = (dict(version=1, token="22", attributes=[1], swizzle=0), 0)
        fns = {name: Mock(return_value=0) for name in ("lt_set_scales", "lt_remember", "lt_rank",
                                                        "lt_prepare", "lt_expand")}
        torch = Mock(cuda=Mock(mem_get_info=lambda: (100000, 100000)))
        with patch.dict("sys.modules", torch=torch), patch.object(cublaslt, "build", return_value="test.so"), \
                patch.object(cublaslt, "Plan", return_value=plan), \
                patch.object(cublaslt, "function", side_effect=lambda lib, fn, *a, **k: fns[fn]):
            output = list(cublaslt.tune(self.op, (), ctx))
            self.assertEqual([c.config["token"] for c in output], ["22"])
            plan.recommend.assert_not_called()
            plan.restore.assert_called_once_with(pending)
            fns["lt_prepare"].assert_not_called()
            fns["lt_expand"].assert_called_once_with(None, 1, 3)
            fns["lt_remember"].assert_called_once_with(None, b"\x11", 1)
            self.assertEqual(ctx.record.call_args.kwargs["count"], 3)
            self.assertEqual(ctx.record.call_args.kwargs["resume_from"], 12)
            pending.pop("cursor")
            with self.assertRaisesRegex(ValueError, "missing CustomFind cursor"):
                list(cublaslt.tune(self.op, (), ctx))
            pending["incomplete"] = False
            self.assertFalse(list(cublaslt.tune(self.op, (), ctx)))
            self.assertEqual(ctx.record.call_args.args[0], "skipped")

    def test_custom_find_restore_binds_seed_bytes_and_axes(self):
        plan = object.__new__(cublaslt.Plan)
        plan.obj, plan.lib = None, None
        axis = b"tile"
        def checkpoint(obj, algo, emit):
            emit(b"\0\x01", 2)
            emit(axis, len(axis))
            return 29
        def restore(obj, algo, cursor, seeds, size):
            self.assertEqual((algo, cursor, seeds, size), (42, 29, b"\0\x01", 2))
            return 0
        with patch.object(cublaslt, "function", side_effect=[checkpoint, restore, checkpoint, restore, checkpoint]):
            row = dict(algo=42, **plan.checkpoint(42))
            plan.restore(row)
            axis = b"new"
            with self.assertRaisesRegex(ValueError, "capabilities changed"):
                plan.restore(row)

    def test_lt_deadline_keeps_finished_batch(self):
        from unittest.mock import Mock
        ctx = Context(None, {}, {}, Mock())
        plan = Mock()
        plan.checkpoint.return_value = {"cursor": 1}
        plan.counts.return_value = dict(count=1, accepted=1, rejected_by_status={})
        with patch.object(cublaslt, "function", side_effect=[lambda *a: 0, lambda *a: True]), \
                patch.object(cublaslt, "monotonic", side_effect=[0, 1, 3, 3]):
            rows = cublaslt._expand(plan, [1], ctx, False, 2)
            self.assertEqual(next(rows), ("custom_find", 0, 0))
            with self.assertRaises(TimeoutError):
                next(rows)
        self.assertTrue(ctx.record.call_args.kwargs["incomplete"])

    def test_strict_replay_and_model_intervals_are_per_precision(self):
        limits = strict_policy(self.cfg["measurement"])
        score = dict(relative_l2=0., peak=0.)
        state = dict(capture={}, formal={}, replay={}, strict_replay={}, execution={}, strict_execution={},
                     aggregate={}, strict_aggregate={}, linear={}, strict_linear={})
        for p in ("BF16", "INT8", "INT4", "NVFP4", "FP8"):
            state["capture"][p] = dict(groups={p: dict(contract=dict(self.op, precision=p))})
            state["formal"][p] = dict(selection=dict(selected="a"), strict_selection=dict(selected="a"))
            state["replay"][p] = dict(id="a", numeric=score)
            state["execution"][p] = dict(worst=score)
            state["linear"][p] = "loose"
        state["formal"]["BF16"]["strict_selection"] = dict(selected="b")
        state["strict_replay"]["BF16"] = dict(id="b", numeric=score)
        state["strict_execution"]["BF16"] = dict(worst=score)
        state["strict_linear"]["BF16"] = "strict"
        state["formal"]["NVFP4"]["strict_selection"] = dict(selected=None)
        view = records.strict_view(state, limits)
        self.assertEqual(view["linear"], {"BF16": "strict", "INT8": "loose", "INT4": "loose", "FP8": "loose"})
        self.assertNotIn("NVFP4", view["replay"])
        self.assertEqual(view["replay"]["BF16"]["id"], "b")
        self.assertEqual(state["replay"]["BF16"]["id"], "a")

    def test_strict_view_never_borrows_a_loose_winner(self):
        limits = strict_policy(self.cfg["measurement"])
        score = dict(relative_l2=.0001, peak=.0002)
        row = dict(selection={"selected": "a"}, strict_selection={"selected": "b"})
        state = dict(formal={"k": row}, replay={"k": dict(id="a", numeric=score)}, strict_replay={},
                     capture={"FP8": {"groups": {"k": {"contract": self.op}}}},
                     execution={"FP8": dict(worst=score)}, aggregate={}, linear={"FP8": {}},
                     strict_execution={}, strict_aggregate={}, strict_linear={})
        view = records.strict_view(state, limits)
        self.assertNotIn("k", view["replay"])
        self.assertNotIn("FP8", view["execution"])
        state["strict_replay"]["k"] = dict(id="b", numeric=score)
        self.assertEqual(records.strict_view(state, limits)["replay"]["k"]["id"], "b")
        row["strict_selection"] = row["selection"]
        shared = records.strict_view(state, limits)
        self.assertIs(shared["replay"]["k"], state["replay"]["k"])
        self.assertIn("FP8", shared["linear"])
        state["replay"]["k"]["numeric"] = dict(score, peak=.003)
        self.assertNotIn("k", records.strict_view(state, limits)["replay"])

    def test_evt_profiler_releases_workspace_between_candidates(self):
        import weakref
        from l1_autotune.backends.cutlass_evt import ProfileCall

        def launch(*args):
            return args

        ref = weakref.ref(launch)
        call = ProfileCall(launch)
        self.assertIs(call.operation, call)
        self.assertEqual(call.operation.run((1,)), (1,))
        del launch, call
        self.assertIsNone(ref())

    def test_lookup_summary_preserves_vendor_meaning(self):
        from l1_autotune.__main__ import _summary
        cfg = dict(attributes=[4, 9, 3, 2, 1], fast_accum=True, swizzle=0)
        entry = dict(contract=self.op, status="selected",
                     implementation=dict(backend="cublaslt", config=cfg, source="upstream"))
        row = _summary(entry)
        self.assertEqual((row["tile_id"], row["stages_id"], row["accumulation"], row["cta_swizzle"]),
                         (9, 3, "FastAccum", 0))
        self.assertNotIn("tile", row)
        entry["implementation"].update(backend="cutlass", config=dict(
            tile=[128, 64, 64], stages=3, compile_swizzle="Identity2", swizzle=1, raster="heuristic"))
        row = _summary(entry)
        self.assertEqual((row["compile_swizzle"], row["reported_swizzle"], row["accumulation"]),
                         ("Identity2", 1, "regular"))

    def test_bf16_parallel_requires_registered_companion_and_reduction(self):
        op = dict(self.op, precision="BF16")
        events = []
        ctx = Context(Path(), {}, {}, lambda event, **kw: events.append(event), {})
        for ready in (set(), {"ready"}):
            groups = list(profile_groups(op, self.cfg["tools"]["cutlass"],
                                         {"ready", "other"}, {}, ctx, ready))
            for _, _, params, names, _ in groups:
                if "--split_k_mode=parallel" in params:
                    self.assertEqual(names, ready)
                    self.assertIn("--kernels=ready", params)
                    self.assertIn("--split_k_slices=2,4,8,16,32", params)
                else:
                    self.assertEqual(names, {"ready", "other"})
                    self.assertFalse(any(v.startswith("--swizzle_size") for v in params))
            self.assertEqual(len(groups), 4 if ready else 2)
        self.assertIn("capability_gap", events)

    def test_default_capabilities_and_strict_contract(self):
        self.assertTrue(self.cfg["allow_fp8_fast_accum"])
        self.assertNotIn("FP8", self.cfg["merged_projections"])
        self.assertNotIn("cutlass_evt", self.cfg["tools"])
        with patch.object(policy, "read_object", return_value={"merged_projections": ["FP8"]}):
            with self.assertRaisesRegex(ValueError, "L2"):
                read_config("merged.json")
        strict = dict(self.cfg, allow_fp8_fast_accum=False)
        with self.assertRaises(ValueError):
            policy.apply(strict, {"allow_fp8_fast_accum": True})
        smoke = read_config(DEFAULT.with_name("smoke.json"))
        for tools in ({"cutlass": {"schedule_extensions": True}}, {"cutlass_evt": {}}):
            with self.assertRaises(ValueError):
                policy.apply(smoke, {"tools": tools})
        with self.assertRaises(ValueError):
            policy.validate({"cutlass_evt": {"stream_k_splits": [4]}})
        strict = contract("FP8", "prefill", "matrix", 32, 128, 256, (), 65536)
        self.assertNotEqual(digest(self.op), digest(strict))
        for op in (strict, dict(self.op, precision="INT8")):
            with self.assertRaisesRegex(ValueError, "FastAccum"):
                check_route(op, "cublaslt", "upstream", dict(level="P0", fast_accum=True), {})

    def test_profiler_fast_and_schedule_permissions_are_independent(self):
        row = dict(Operation="cutlass_tensorop_s16832fastaccumgemm", Provider="CUTLASS",
                   OperationKind="gemm", gemm_kind="universal", Disposition="not_verified",
                   Status="success", m="32", n="128", k="256", A="fe4m3:row", B="fe4m3:column",
                   C="f32:row", D="f32:row", accum="f32", alpha="1", beta="0", batch_count="1",
                   split_k_mode="serial", split_k_slices="1", Runtime="0.02", cta_m="64", cta_n="64",
                   cta_k="64", stages="3")
        cfg = parse(row, self.op, "row")
        self.assertTrue(cfg["fast_accum"])
        self.assertIsNone(parse(row, dict(self.op, allow_fp8_fast_accum=False), "row"))
        check_route(self.op, "cutlass", "upstream", dict(cfg, level="P0"), {})
        variant = dict(cfg, level="P1", schedule_variant=True)
        with self.assertRaisesRegex(ValueError, "schedule variant"):
            check_route(self.op, "cutlass", "official_template", variant, {})
        check_route(self.op, "cutlass", "official_template", variant, {"schedule_extensions": True})

    def test_mode_is_part_of_heuristic_evidence(self):
        op = self.op
        uid = discovery_key(physical(op), "cublaslt")
        group = dict(contract=op, calls=[["a", 0]], inputs={}, baseline={})
        cap = dict(groups={digest(op): group}, request={"observed_contracts": 1})
        candidate = dict(backend="cublaslt", config=dict(token="same", fast_accum=True, level="P0"),
                         source="upstream", files=[], sha256={}, workspace=0)
        batch = dict(backend="cublaslt", status="returned", reason=None, implementations=[candidate])
        state = dict(discovery={uid: batch}, capture={"FP8": cap}, formal={}, replay={})
        reg = dict(schema=3, config=self.cfg)
        for query, recommendation in [(False, False), (False, True), (True, False), (True, True)]:
            events = [dict(event="heuristic", backend="cublaslt", key=uid, fast_accum=query, status=0, returned=1),
                      dict(event="recommended", backend="cublaslt", key=uid, fast_accum=recommendation,
                           token="same", rank=0)]
            with patch.object(audit, "rows", return_value=events):
                if query and recommendation:
                    self.assertEqual(audit.coverage(Path(), reg, state, False)["selected"], 1)
                else:
                    with self.assertRaisesRegex(ValueError, "nomination"):
                        audit.coverage(Path(), reg, state, False)

    def test_supplement_requires_the_same_profiler_library(self):
        uid = discovery_key(self.op, "cutlass")
        config = dict(kernel="standard", transpose=False, output_order="row", split=1, parallel=False,
                      stream_k=False, swizzle=1, raster="heuristic", cluster=[], tile=[128,128,64], stages=3,
                      level="P0", embedded=True, library_sha256="supplement")
        data = dict(backend="cutlass", source="upstream", config=config,
                    sha256={"artifacts/cutlass/native_gemm.so": "supplement"})
        state = dict(discovery={uid: dict(backend="cutlass", implementations=[data])})
        reg = dict(schema=4, config=self.cfg, environment=dict(tools={"cutlass": {"library_sha256":"vendor"}}),
                   cutlass_build={"library_sha256":"supplement"})
        for library in ("supplement", "vendor"):
            evidence = {uid: {(library, nomination(config))}}
            if library == "vendor":
                with self.assertRaisesRegex(ValueError, "nomination"):
                    audit._check_sources(None, state, evidence, {uid:self.op}, reg)
            else:
                audit._check_sources(None, state, evidence, {uid:self.op}, reg)

    def test_missing_supplement_does_not_exclude_installed_profiler(self):
        from l1_autotune.backends import cutlass
        info = dict(installed=True, supplement=dict(available=False, reason="not supported"))
        ctx = Context(Path(), {}, {"nvmmh": False}, None, info)
        with patch.object(cutlass, "bridge", return_value="manifest.so"), \
                patch.object(cutlass, "library", return_value=(None, "vendor", {})), \
                patch.object(cutlass, "_profile", return_value=iter(["installed"])) as profile:
            self.assertEqual(list(cutlass.tune(self.op, (), ctx)), ["installed"])
            self.assertEqual(profile.call_count, 1)

    def test_repair_reuses_installed_bridge_without_touching_extra_profiler(self):
        from l1_autotune.backends import cutlass
        prior = [dict(config=dict(library_sha256=sha), files=[sha + ".so"]) for sha in ("extra", "vendor")]
        opts = dict(_previous=dict(implementations=prior), _native_only=True)
        info = dict(installed=True, supplement=dict(available=True))
        ctx = Context(Path(), {}, opts, None, info)
        with patch.object(cutlass, "bridge", side_effect=AssertionError("unexpected build")), \
                patch.object(cutlass, "library", return_value=(None, "vendor", {})), \
                patch.object(cutlass, "_profile", return_value=iter(["installed"])) as profile:
            self.assertEqual(list(cutlass.tune(self.op, (), ctx)), ["installed"])
            self.assertEqual(profile.call_count, 1)
            self.assertEqual(profile.call_args.args[6], "vendor.so")

    def test_mixed_registry(self):
        catalog = {"standard": dict(swizzle="Identity8", variant=False, runtime_axes=[]),
                   "mapped": dict(swizzle="Identity2", variant=True, runtime_axes=[]),
                   "stream": dict(swizzle="StreamK", variant=True, runtime_axes=[]),
                   "installed_stream": dict(swizzle="StreamK", variant=False, runtime_axes=[]),
                   "modern": dict(swizzle=None, variant=False, runtime_axes=["swizzle_size"])}
        opts = self.cfg["tools"]["cutlass"]
        events = []
        ctx = Context(Path(), {}, opts, lambda event, **kw: events.append(kw), {})
        for enabled in [False, True]:
            found = set()
            for _, _, args, names, grade in profile_groups(
                    self.op, dict(opts, schedule_extensions=enabled), set(catalog), catalog, ctx):
                found.update(names)
                self.assertEqual(grade == "P1", bool(names & {"mapped", "stream"}))
                self.assertEqual("modern" in names, "--swizzle_size=1,2,4,8" in args)
                self.assertFalse(any(a.startswith("--raster_order=") for a in args))
                if "stream" in names:
                    self.assertNotIn("--split_k_mode=parallel", args)
                    self.assertIn("--split_k_slices=1", args)
                if "installed_stream" in names:
                    self.assertIn("--split_k_slices=1,2,4,8,16,32", args)
            self.assertEqual(found, set(catalog) if enabled else {"standard", "modern", "installed_stream"})
        self.assertTrue(any(e.get("axes") == ["raster_order"] for e in events))

    def test_fused_workspace_and_integer_checks(self):
        op = dict(self.op, precision="INT8", workspace=0, boundary="prepacked_to_bf16_rne")
        with self.assertRaises(Unsupported):
            physical(op)
        native = physical(op, "cutlass_evt")
        self.assertEqual((native["m"], native["staging"], native["slabs"]), (32, 0, 1))
        args = ("A", "W", "row", "channel")
        self.assertEqual(list(blocks(native, args)), [args])
        sample = dict(points=512, int32_checked=0, relative_l2=0., peak=0.)
        check_evidence(op, {"a": []}, {"a": sample}, "cutlass_evt", self.cfg["measurement"])
        with self.assertRaisesRegex(ValueError, "INT32"):
            check_evidence(op, {"a": []}, {"a": sample}, "cutlass", self.cfg["measurement"])
        with self.assertRaisesRegex(ValueError, "visitor"):
            check_route(native, "cutlass_evt", "official_template", dict(level="P1", split=2), {})
