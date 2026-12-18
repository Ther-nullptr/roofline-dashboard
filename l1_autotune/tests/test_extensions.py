"""Offline contract and evidence checks. No device emulation or model packages."""
from pathlib import Path
import unittest
from unittest.mock import patch

from l1_autotune import policy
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
        self.assertEqual(read_config(DEFAULT.with_name("extended.json"))["calibration_sizes"], [4096, 8192])
        with patch("l1_autotune.policy.read_object", return_value={"merged_projections": ["FP8"]}):
            with self.assertRaisesRegex(ValueError, "L2"):
                read_config()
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

    def test_mixed_registry(self):
        catalog = {"standard": dict(swizzle="Identity8", variant=False, runtime_axes=[]),
                   "mapped": dict(swizzle="Identity2", variant=True, runtime_axes=[]),
                   "stream": dict(swizzle="StreamK", variant=True, runtime_axes=[]),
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
                    self.assertIn("--split_k_slices=1,2,4,8,16,32", args)
            self.assertEqual(found, set(catalog) if enabled else {"standard", "modern"})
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
