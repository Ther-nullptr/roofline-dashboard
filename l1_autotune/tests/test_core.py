"""Small, standard-library-only interface and arithmetic checks."""
import inspect
import unittest

from l1_autotune import hardware
from l1_autotune.backends import NAMES, Unsupported
from l1_autotune.backends.cublaslt import _alignments
from l1_autotune.backends.cutlass import _parallel_args, parse, requests
from l1_autotune.contracts import DEFAULT, physical, read_config, workspace_bytes
from l1_autotune.discovery import discovery_key
from l1_autotune.evaluation.timing import decide, orders, relation
from l1_autotune.models.llama import projection_groups
from l1_autotune.pipeline import register


class CoreTests(unittest.TestCase):
    def test_entry_points(self):
        defaults = {"cutlass", "cublaslt", "triton"}
        self.assertEqual(set(NAMES), defaults | {"cutlass_evt"})
        self.assertEqual(set(read_config()["tools"]), set(NAMES))
        self.assertEqual(set(read_config(DEFAULT.with_name("smoke.json"))["tools"]), defaults)
        for name in NAMES:
            tool = hardware.module(name)
            for entry, count in (("probe", 2), ("tune", 3), ("load", 3)):
                self.assertEqual(len(inspect.signature(getattr(tool, entry)).parameters), count)

    def test_smoke_is_bounded(self):
        cfg = read_config(DEFAULT.with_name("smoke.json"))
        self.assertEqual(cfg["limit_per_family_phase"], 1)
        self.assertEqual(cfg["load"]["decode"], 2)
        self.assertEqual(cfg["precisions"], ["BF16"])
        self.assertEqual(cfg["tools"]["cublaslt"]["recommendations"], 4)
        self.assertEqual(read_config()["tools"]["cublaslt"]["recommendations"], "auto")
        with self.assertRaisesRegex(ValueError, "bounded config"):
            register(read_config(), None, functional=True)

    def test_projection_roles(self):
        roles = lambda merged: [name for _, _, names in projection_groups(merged) for name in names]
        self.assertEqual(roles(False), roles(True))
        self.assertEqual(len(roles(True)), 7)

    def test_scope_follows_recipe(self):
        cfg = dict(read_config(), precisions=["INT8", "INT4"], families=["scale", "pack"])
        plan = hardware.preview(cfg, {"device": None, "tools": {}})
        self.assertEqual(plan["families"], {"INT8": ["scale"], "INT4": ["scale", "pack"]})

    def test_disabled_backends(self):
        for name in ("tilelang", "tvm"):
            with self.assertRaisesRegex(ValueError, "unknown tuning backend"):
                hardware.module(name)

    def test_workspace_and_discovery(self):
        op = dict(family="matrix", m=2048, n=14336, k=4096, precision="INT8",
                  workspace=32 << 20, phase="prefill")
        plan = physical(op)
        self.assertEqual(plan["m"] * plan["slabs"], op["m"])
        self.assertEqual(plan["workspace"] + plan["staging"], op["workspace"])
        with self.assertRaises(Unsupported):
            physical(dict(op, workspace=1))
        self.assertEqual(discovery_key(plan, "cutlass"), discovery_key(dict(plan, phase="decode"), "cutlass"))
        self.assertNotEqual(discovery_key(plan, "cutlass"), discovery_key(plan, "triton"))

    def test_alignment_of_all_slabs(self):
        op = dict(m=2, slabs=2, inputs=[dict(alignment=256, stride=[48, 1]), dict(alignment=128)])
        self.assertEqual(_alignments(op), (32, 128))
        self.assertEqual(_alignments(dict(op, slabs=1)), (256, 128))

    def test_unlimited_workspace(self):
        cfg = read_config()
        self.assertIsNone(cfg["workspace_mib"])
        for size in (12 << 30, 48 << 30):
            self.assertEqual(workspace_bytes(cfg, size), size)
            self.assertEqual(workspace_bytes(dict(cfg, workspace_mib=64), size), 64 << 20)
            for p in ("INT8", "INT4"):
                op = dict(precision=p, family="matrix", m=2048, n=14336, k=4096,
                          workspace=workspace_bytes(cfg, size))
                self.assertEqual(physical(op)["slabs"], 1)

    def test_integer_single_row(self):
        op = dict(precision="INT8", m=1, n=1024, k=4096, workspace=1 << 30)
        calls = {v: args for _, v, args in requests(op, {})}
        self.assertIn("--m=1", calls["direct_column"])
        self.assertIn("--D=s32:column", calls["direct_column"])
        self.assertIn("--m=1024", calls["column"])
        self.assertNotIn("direct_column", [v for _, v, _ in requests(dict(op, m=2), {})])

    def test_profiler_defaults(self):
        for precision in ("BF16", "INT8", "INT4", "FP8"):
            op = dict(precision=precision, m=1, n=4096, k=4096)
            for _, _, args in requests(op, {}):
                self.assertFalse(any(arg.startswith(("--split", "--swizzle", "--raster", "--cluster"))
                                     for arg in args))
        smoke = read_config(DEFAULT.with_name("smoke.json"))["tools"]["cutlass"]
        self.assertFalse(smoke["schedule_extensions"])
        self.assertEqual(smoke["bf16_split_k"], [1])

    def test_fp8_profiler_and_fast_accumulation(self):
        op = dict(precision="FP8", m=1, n=1024, k=4096)
        calls = {v: args for _, v, args in requests(op, {})}
        self.assertIn("--D=f32:column", calls["direct_column"])
        self.assertIn("--m=1024", calls["column"])
        name = "cutlass_tensorop_s16832gemm_e4m3_256x128_64x3_tn_align16"
        row = dict(Operation=name, Provider="CUTLASS", OperationKind="gemm", gemm_kind="universal",
                   Disposition="not_verified", Status="success", m="1024", n="1", k="4096",
                   A="fe4m3:row", B="fe4m3:column", C="f32:column", D="f32:column", accum="f32",
                   alpha="1", beta="0", batch_count="1", split_k_mode="serial", split_k_slices="1",
                   Runtime="0.02", cta_m="256", cta_n="128", cta_k="64", stages="3")
        self.assertTrue(parse(row, op, "column")["transpose"])
        self.assertNotIn("warp_count", parse(row, op, "column"))
        tensor = dict(row, op_class="tensorop", warps_m="4", warps_n="2", warps_k="1",
                      inst_m="16", inst_n="8", inst_k="32")
        geometry = parse(tensor, op, "column")
        self.assertEqual(geometry["warp_count"], [4, 2, 1])
        self.assertEqual(geometry["instruction"], [16, 8, 32])
        stream = dict(row, Operation=name.replace("cutlass_", "cutlass_stream_k_"), split_k_slices="4")
        self.assertTrue(parse(stream, op, "column")["stream_k"])
        self.assertEqual(parse(stream, op, "column")["split"], 4)
        self.assertIsNone(parse(dict(stream, split_k_mode="parallel"), op, "column"))
        self.assertTrue(parse(dict(row, split_k_mode="parallel", split_k_slices="4"),
                              op, "column")["parallel"])
        self.assertIsNone(parse(dict(row, B="fe5m2:column"), op, "column"))
        row["Operation"] = name.replace("16832gemm", "16832fastaccumgemm")
        self.assertIsNone(parse(row, op, "column"))
        self.assertIsNotNone(parse(row, dict(op, allow_fp8_fast_accum=True), "column"))

    def test_fp8_scheduler_axes(self):
        op = dict(precision="FP8", m=2048, n=1024, k=4096)
        options = read_config()["tools"]["cutlass"]
        calls = [args for _, view, args in requests(op, options) if view == "column"]
        self.assertEqual(len(calls), 2)
        serial, parallel = calls
        self.assertIn("--split_k_mode=serial", serial)
        self.assertIn("--split_k_slices=1,2,4,8,16,32", serial)
        self.assertIn("--split_k_mode=parallel", parallel)
        self.assertIn("--split_k_slices=2,4,8,16,32", parallel)
        self.assertTrue(any(s.startswith("--ignore-kernels=") and "_stream_k" in s for s in parallel))
        self.assertIn("--split_k_slices=2,4,8,16,28", _parallel_args(parallel, {32: 28}))
        self.assertEqual(_parallel_args(serial, {32: 28}), serial)
        self.assertIn("--split_k_slices=2,4,8,16", _parallel_args(parallel, {32: 16}))
        self.assertIn("--swizzle_size=1,2,4,8", serial)
        with self.assertRaises(ValueError):
            list(requests(op, {"fp8_split_k": [1, 0]}))

    def test_integer_profiler_splits(self):
        options = read_config()["tools"]["cutlass"]
        for precision in ("INT8", "INT4", "BF16"):
            for m, k in ((1, 4096), (2048, 14336)):
                op = dict(precision=precision, m=m, n=4096, k=k)
                for _, _, args in requests(op, options):
                    axis = [s for s in args if s.startswith("--split")]
                    if precision == "BF16":
                        self.assertIn(axis, ([], ["--split_k_mode=parallel", "--split_k_slices=2,4,8,16,32"]))
                    else:
                        self.assertEqual(axis, ["--split_k_slices=1,2,4,8,16,32"])

    def test_pairing_and_reversal(self):
        for i in range(3):
            self.assertEqual(sorted(row[i] for row in orders(3, 3, 9)), [0, 1, 2])
        cfg = dict(formal=3, replay=3, tie=.01, drift=.2)
        def series(us):
            return dict(mode="warm_anchor", samples_ms={"model": [2]*3, "candidate": [us]*3},
                        before=[2]*3, after=[2]*3)
        self.assertEqual(decide(series(1), series(1), "model", cfg)["selected"], "candidate")
        self.assertIsNone(decide(series(1), series(3), "model", cfg)["selected"])
        self.assertIsNone(decide(series(1), dict(series(1), after=[3]*3), "model", cfg)["selected"])
        self.assertEqual(decide(series(2), series(2), "model", cfg)["selected"], "model")

    def test_tie_boundary_is_independent_of_candidate_order(self):
        cfg = read_config()["measurement"]
        def series(stage, candidate, cost):
            rounds = cfg[stage]
            return dict(mode="warm_anchor", samples_ms={"model": [1.] * rounds, candidate: [cost] * rounds},
                        before=[1.] * cfg["formal"], after=[1.] * cfg["formal"])

        for cost, expected in ((.99005, 0), (.99, 1), (.98, 1), (1.02, -1)):
            with self.subTest(cost=cost):
                self.assertEqual(relation([cost] * 7, [1.] * 7, .01), expected)
                self.assertEqual(relation([1.] * 7, [cost] * 7, .01), -expected)
        self.assertEqual(relation([9.9] * 7, [10.] * 7, .01), 1)
        self.assertEqual(relation([10.] * 7, [9.9] * 7, .01), -1)
        self.assertEqual(relation([9.900000000000002] * 7, [10.] * 7, .01), 0)
        for name in ("a", "z"):
            formal, replay = (series(stage, name, .99005) for stage in ("formal", "replay"))
            self.assertEqual(decide(formal, replay, "model", cfg), dict(status="retained", selected="model"))
            self.assertEqual(decide(formal, replay, "model", cfg, legacy=True)["status"], "no_common_winner")
            self.assertEqual(decide(series("formal", name, .99), series("replay", name, .99),
                                    "model", cfg)["selected"], name)
