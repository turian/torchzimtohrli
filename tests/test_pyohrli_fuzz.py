"""Offline pure-stdlib unit tests and planted negative controls for tools/pyohrli_fuzz/.

Covers classifier soundness, within-tolerance path coverage, stereo/mono and
eager/fused backend parity, planted CUDA FMAD control and no-op meta-control,
bounded stderr/stdout reads, truncated EOF rejection, BaseException cleanup,
dead worker restart tracking, witness confidentiality boundaries, and
modal_fuzz.py staging provenance and CLI validation.
"""
from __future__ import annotations

import ast
import functools
import hashlib
import importlib.util
import io
import itertools
import json
import math
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
HARNESS = ROOT / "tools" / "pyohrli_fuzz"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


protocol = _load("pyohrli_fuzz_protocol_355", HARNESS / "protocol.py")
fuzz_driver = _load("pyohrli_fuzz_driver_355", HARNESS / "fuzz_driver.py")
modal_fuzz = _load("pyohrli_fuzz_modal_355", HARNESS / "modal_fuzz.py")


FAULT_MOCK_WORKER = textwrap.dedent(r"""
import hashlib, os, struct, sys, time

mode = sys.argv[1]
commit = "bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94"

if mode == "bad-ready-with-secret-stderr":
    sys.stderr.write("SECRET_STDERR_CANARY_98765\n")
    sys.stderr.flush()
    sys.stdout.write(f"READY\tAVX2\t0x4000\t0x4000\tgcc-14.2.0\t{commit}\n")
    sys.stdout.flush()
    sys.exit(0)

if mode == "stall-before-ready":
    time.sleep(10.0)
    sys.exit(0)

sys.stdout.write(f"READY\tSSE2\t0x4000\t0x4000\tgcc-14.2.0\t{commit}\n")
sys.stdout.flush()

for raw in sys.stdin:
    line = raw.rstrip("\r\n")
    if not line:
        continue
    parts = line.split("\t")
    cmd = parts[0]
    req_id = parts[1] if len(parts) >= 2 else ""
    if cmd == "QUIT":
        sys.stdout.write(f"BYE\t{req_id}\n")
        sys.stdout.flush()
        break
    if cmd == "PING":
        sys.stdout.write(f"PONG\t{req_id}\n")
        sys.stdout.flush()
        continue
    if cmd in ("EVAL", "VERIFY_DISTANCE"):
        ref_path = parts[2]
        if "truncated-eof" in ref_path:
            # Emit partial valid-looking OK prefix without trailing newline, then exit.
            sys.stdout.write(f"OK\t{req_id}\t3f000000\t3fe0000000000000\t1")
            sys.stdout.flush()
            sys.exit(0)
        if "oversized-stdout" in ref_path:
            sys.stdout.write("A" * 2048 + "\n")
            sys.stdout.flush()
            continue
        if "runaway-stderr-stall" in ref_path:
            sys.stderr.write("E" * 4096)
            sys.stderr.flush()
            time.sleep(10.0)
            continue
        if "soft-stderr-stall" in ref_path:
            sys.stderr.write("E" * 600)
            sys.stderr.flush()
            time.sleep(10.0)
            continue
        if "secret-err" in ref_path:
            sys.stderr.write("SECRET_EVAL_STDERR_424242\n")
            sys.stderr.flush()
            sys.stdout.write(f"ERR\t{req_id}\tworker:io\tSECRET_WORKER_MSG_111\n")
            sys.stdout.flush()
            continue
        if "stall-after-req" in ref_path:
            time.sleep(10.0)
            continue
        pid_hex = struct.pack(">f", float(os.getpid() % 1000) / 1000.0).hex()
        f64_hex = struct.pack(">d", float(os.getpid() % 1000) / 1000.0).hex()
        p_sha = hashlib.sha256(b"\x00\x00\x00\x00\x00\x00\x00\x00").hexdigest()
        sys.stdout.write(f"OK\t{req_id}\t{pid_hex}\t{f64_hex}\t1\t{p_sha}\t1\n")
        sys.stdout.flush()
""")


class ArrayPerturbationTests(unittest.TestCase):
    def test_driver_array_step_matches_the_tested_scalar_step(self):
        # The driver perturbs NumPy arrays; its step must be the one the protocol helpers make.
        import numpy as np

        words = (0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x007FFFFF, 0x00800000,
                 0x3E800000, 0xBE800000, 0x3F7FFFFF, 0xBF7FFFFF, 0x3F800000, 0xBF800000)
        values = np.array(words, dtype=np.uint32).view(np.float32)
        for direction in (-1, 1):
            stepped = fuzz_driver._perturb_array_1ulp(values, direction)
            expected = np.array(protocol.perturb_f32_ulp(values.tolist(), direction), dtype=np.float32)
            self.assertEqual(stepped.view(np.uint32).tolist(), expected.view(np.uint32).tolist())


class ClassifierSoundnessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.p_a = "1" * 64
        self.p_b = "2" * 64
        self.p_c = "3" * 64
        self.p_d = "4" * 64

    def test_requires_positive_same_path_agreement_for_dtw_tie_flip(self):
        # Positive control 1: C++ flips onto Torch's baseline path and agrees within tol.
        cls = protocol.classify_divergence(
            protocol.EvalSnapshot(0.25, 10, self.p_a),
            protocol.EvalSnapshot(0.31, 11, self.p_b),
            [
                protocol.UlpProbeOutcome(
                    "ref+1ulp",
                    protocol.EvalSnapshot(0.31, 11, self.p_b),
                    protocol.EvalSnapshot(0.31, 11, self.p_b),
                )
            ],
            abs_tol=1e-6,
        )
        self.assertEqual(cls.classification, "dtw_tie_flip")
        self.assertTrue(cls.cpp_1ulp_matched_torch_path)
        self.assertFalse(cls.any_nonfinite_probe)

        # Positive control 2: Torch flips onto C++'s baseline path and agrees within tol.
        cls = protocol.classify_divergence(
            protocol.EvalSnapshot(0.25, 10, self.p_a),
            protocol.EvalSnapshot(0.31, 11, self.p_b),
            [
                protocol.UlpProbeOutcome(
                    "est-1ulp",
                    protocol.EvalSnapshot(0.25, 10, self.p_a),
                    protocol.EvalSnapshot(0.25, 10, self.p_a),
                )
            ],
            abs_tol=1e-6,
        )
        self.assertEqual(cls.classification, "dtw_tie_flip")
        self.assertTrue(cls.torch_1ulp_matched_cpp_path)

    def test_planted_negative_control_cpp_flipped_without_agreement_is_unresolved(self):
        # C++ flips A -> C while Torch stays B -> B: zero path agreement.
        # Must NEVER be excused as dtw_tie_flip.
        cls = protocol.classify_divergence(
            protocol.EvalSnapshot(0.25, 10, self.p_a),
            protocol.EvalSnapshot(0.31, 11, self.p_b),
            [
                protocol.UlpProbeOutcome(
                    "ref+1ulp",
                    protocol.EvalSnapshot(0.28, 10, self.p_c),
                    protocol.EvalSnapshot(0.31, 11, self.p_b),
                ),
            ],
            abs_tol=1e-6,
        )
        self.assertEqual(cls.classification, "unresolved_path_sensitive")
        self.assertTrue(cls.cpp_path_flipped_on_1ulp)
        self.assertFalse(cls.cpp_1ulp_matched_torch_path)
        self.assertFalse(cls.torch_1ulp_matched_cpp_path)
        self.assertIsNone(cls.agreeing_probe_max_diff)

    def test_agreement_and_a_baseline_path_must_come_from_one_probe(self):
        # One probe agrees on a third path. Another lands on Torch's baseline without agreeing.
        cls = protocol.classify_divergence(
            protocol.EvalSnapshot(0.25, 10, self.p_a),
            protocol.EvalSnapshot(0.31, 11, self.p_b),
            [
                protocol.UlpProbeOutcome(
                    "ref+1ulp",
                    protocol.EvalSnapshot(0.28, 10, self.p_c),
                    protocol.EvalSnapshot(0.28, 10, self.p_c),
                ),
                protocol.UlpProbeOutcome(
                    "est+1ulp",
                    protocol.EvalSnapshot(0.31, 11, self.p_b),
                    protocol.EvalSnapshot(0.50, 12, self.p_d),
                ),
            ],
            abs_tol=1e-6,
        )
        self.assertTrue(cls.cpp_1ulp_matched_torch_path)
        self.assertEqual(cls.agreeing_probe_max_diff, 0.0)
        self.assertEqual(cls.classification, "unresolved_path_sensitive")

    def test_planted_negative_control_torch_flipped_or_no_same_probe_agreement_is_unresolved(self):
        # Torch flips B -> C while C++ stays A -> A.
        cls_torch_flip = protocol.classify_divergence(
            protocol.EvalSnapshot(0.25, 10, self.p_a),
            protocol.EvalSnapshot(0.31, 11, self.p_b),
            [
                protocol.UlpProbeOutcome(
                    "ref-1ulp",
                    protocol.EvalSnapshot(0.25, 10, self.p_a),
                    protocol.EvalSnapshot(0.35, 11, self.p_c),
                ),
            ],
            abs_tol=1e-6,
        )
        self.assertEqual(cls_torch_flip.classification, "unresolved_path_sensitive")
        self.assertTrue(cls_torch_flip.torch_path_flipped_on_1ulp)

        # C++ moves A -> B while Torch simultaneously moves B -> C: no probe has p_same_path.
        cls_crossing = protocol.classify_divergence(
            protocol.EvalSnapshot(0.25, 10, self.p_a),
            protocol.EvalSnapshot(0.31, 11, self.p_b),
            [
                protocol.UlpProbeOutcome(
                    "ref+1ulp",
                    protocol.EvalSnapshot(0.31, 11, self.p_b),
                    protocol.EvalSnapshot(0.50, 12, self.p_c),
                ),
            ],
            abs_tol=1e-6,
        )
        self.assertEqual(cls_crossing.classification, "unresolved_path_sensitive")
        self.assertTrue(cls_crossing.cpp_1ulp_matched_torch_path)
        self.assertIsNone(cls_crossing.agreeing_probe_max_diff)

        # Both move to a third path C != A and C != B.
        cls_third = protocol.classify_divergence(
            protocol.EvalSnapshot(0.25, 10, self.p_a),
            protocol.EvalSnapshot(0.31, 11, self.p_b),
            [
                protocol.UlpProbeOutcome(
                    "ref+1ulp",
                    protocol.EvalSnapshot(0.28, 10, self.p_c),
                    protocol.EvalSnapshot(0.28, 10, self.p_c),
                ),
            ],
            abs_tol=1e-6,
        )
        self.assertEqual(cls_third.classification, "unresolved_path_sensitive")

    def test_planted_negative_control_nonfinite_probes_rejected_unconditionally(self):
        for bad_val in (math.nan, math.inf, -math.inf):
            with self.subTest(bad_val=bad_val):
                # Even if probe 1 is a valid tie flip, probe 2 returning nonfinite on
                # disagreeing paths must be rejected unconditionally.
                cls = protocol.classify_divergence(
                    protocol.EvalSnapshot(0.25, 10, self.p_a),
                    protocol.EvalSnapshot(0.31, 11, self.p_b),
                    [
                        protocol.UlpProbeOutcome(
                            "ref+1ulp",
                            protocol.EvalSnapshot(0.31, 11, self.p_b),
                            protocol.EvalSnapshot(0.31, 11, self.p_b),
                        ),
                        protocol.UlpProbeOutcome(
                            "est+1ulp",
                            protocol.EvalSnapshot(0.25, 10, self.p_a),
                            protocol.EvalSnapshot(bad_val, 12, self.p_d),
                        ),
                    ],
                    abs_tol=1e-6,
                )
                self.assertEqual(cls.classification, "path_divergence")
                self.assertTrue(cls.any_nonfinite_probe)

        # Nonfinite on an agreeing-path probe -> same_path_divergence.
        cls_same = protocol.classify_divergence(
            protocol.EvalSnapshot(0.25, 10, self.p_a),
            protocol.EvalSnapshot(0.31, 11, self.p_b),
            [
                protocol.UlpProbeOutcome(
                    "ref+1ulp",
                    protocol.EvalSnapshot(math.nan, 11, self.p_b),
                    protocol.EvalSnapshot(0.31, 11, self.p_b),
                ),
            ],
            abs_tol=1e-6,
        )
        self.assertEqual(cls_same.classification, "same_path_divergence")
        self.assertTrue(cls_same.any_nonfinite_probe)


class PathCoverageAndStereoBackendParityTests(unittest.TestCase):
    def _cpp_result(self, dist: float, path_sha: str, path_len: int = 8) -> protocol.CppEvalResult:
        return protocol.CppEvalResult(
            req_id="r1",
            dist_f32_hex=protocol.float32_to_hex(dist),
            dist_f64_hex=protocol.float64_to_hex(dist),
            distance=protocol.hex_to_float32(protocol.float32_to_hex(dist)),
            path_len=path_len,
            path_sha256=path_sha,
            num_steps=path_len,
        )

    def test_bit_exact_and_within_tol_path_mismatches_fail_loudly_without_cap_of_10(self):
        p_cpp = "a" * 64
        p_wrong = "b" * 64
        stats = fuzz_driver._new_stats()
        bstat = stats["by_backend"].setdefault("cpu/torch", fuzz_driver._new_backend_stats())

        # Positive control: bit-exact distance with matching path.
        cpp_r = self._cpp_result(0.25, p_cpp)
        fuzz_driver._evaluate_channel_comparison(
            case_label="exact_ok",
            family="periodic_loop",
            bkey="cpu/torch",
            ch=0,
            channels=1,
            samples=564,
            val=0.25,
            cpp_r=cpp_r,
            abs_tol=1e-6,
            verify_path=True,
            verify_paths_enabled=True,
            mono_path_eval_fn=lambda: protocol.EvalSnapshot(0.25, 8, p_cpp),
            classify_fn=lambda snap: self.fail("should not classify within-tol pair"),
            input_hashes_fn=lambda: ("1" * 64, "2" * 64, "3" * 64),
            bstat=bstat,
            stats=stats,
        )
        self.assertEqual(bstat["paths_checked"], 1)
        self.assertEqual(bstat["paths_matched"], 1)
        self.assertEqual(bstat["within_tol_path_mismatches"], 0)
        self.assertEqual(fuzz_driver._count_stage_failures(stats), 0)

        # Planted negative control 1: bit-exact distance (0.0 diff) yet WRONG path.
        fuzz_driver._evaluate_channel_comparison(
            case_label="exact_wrong_path",
            family="silence_plateau",
            bkey="cpu/torch",
            ch=0,
            channels=1,
            samples=564,
            val=0.25,
            cpp_r=cpp_r,
            abs_tol=1e-6,
            verify_path=True,
            verify_paths_enabled=True,
            mono_path_eval_fn=lambda: protocol.EvalSnapshot(0.25, 8, p_wrong),
            classify_fn=lambda snap: self.fail("within-tol mismatch handled directly"),
            input_hashes_fn=lambda: ("1" * 64, "2" * 64, "3" * 64),
            bstat=bstat,
            stats=stats,
        )
        self.assertEqual(bstat["paths_checked"], 2)
        self.assertEqual(bstat["paths_matched"], 1)
        self.assertEqual(bstat["within_tol_path_mismatches"], 1)
        self.assertEqual(stats["within_tol_path_mismatches"], 1)
        self.assertEqual(stats["above_threshold_divergences"][-1]["classification"], "within_tol_path_mismatch")
        self.assertTrue(stats["above_threshold_divergences"][-1]["is_bit_exact"])
        self.assertEqual(fuzz_driver._count_stage_failures(stats), 1)

        # Planted negative control 2: 15 non-bit-exact pairs within abs_tol (past cap=10),
        # with pair #13 having a wrong path -> MUST still check path and fail loudly!
        stats2 = fuzz_driver._new_stats()
        bstat2 = stats2["by_backend"].setdefault("cpu/torch", fuzz_driver._new_backend_stats())
        val_nbe = protocol.nextafter_f32(0.25, +1)
        for i in range(15):
            snap_path = p_wrong if i == 12 else p_cpp
            fuzz_driver._evaluate_channel_comparison(
                case_label=f"nbe_{i}",
                family="near_identical",
                bkey="cpu/torch",
                ch=0,
                channels=1,
                samples=564,
                val=val_nbe,
                cpp_r=cpp_r,
                abs_tol=1e-6,
                verify_path=False,  # Even when stride doesn't fire, non-bit-exact checks path!
                verify_paths_enabled=True,
                mono_path_eval_fn=lambda sp=snap_path: protocol.EvalSnapshot(val_nbe, 8, sp),
                classify_fn=lambda snap: self.fail("should not classify within-tol pair"),
                input_hashes_fn=lambda: ("1" * 64, "2" * 64, "3" * 64),
                bstat=bstat2,
                stats=stats2,
            )
        self.assertEqual(len(stats2["non_bit_exact_witnesses"]), protocol.DEFAULT_MAX_NON_BIT_EXACT_WITNESSES)
        self.assertEqual(bstat2["paths_checked"], 15)
        self.assertEqual(bstat2["paths_matched"], 14)
        self.assertEqual(bstat2["within_tol_path_mismatches"], 1)
        self.assertEqual(fuzz_driver._count_stage_failures(stats2), 1)

        # Explicit skipped path coverage count when verify_path=False on bit-exact pair.
        fuzz_driver._evaluate_channel_comparison(
            case_label="exact_skipped",
            family="broadband_noise",
            bkey="cpu/torch",
            ch=0,
            channels=1,
            samples=564,
            val=0.25,
            cpp_r=cpp_r,
            abs_tol=1e-6,
            verify_path=False,
            verify_paths_enabled=True,
            mono_path_eval_fn=lambda: self.fail("should skip path eval when verify_path=False & bit-exact"),
            classify_fn=lambda snap: self.fail("should not classify"),
            input_hashes_fn=lambda: ("1" * 64, "2" * 64, "3" * 64),
            bstat=bstat2,
            stats=stats2,
        )
        self.assertEqual(bstat2["paths_skipped"], 1)
        self.assertEqual(bstat2["paths_checked"] + bstat2["paths_skipped"], bstat2["channel_evals"])

    def test_unresolved_path_sensitive_counted_as_failure_not_tie_flip(self):
        p_cpp = "a" * 64
        p_torch = "b" * 64
        cpp_r = self._cpp_result(0.25, p_cpp)
        stats = fuzz_driver._new_stats()
        bstat = stats["by_backend"].setdefault("cpu/torch", fuzz_driver._new_backend_stats())

        def fake_classify(snap: protocol.EvalSnapshot):
            return (
                protocol.DivergenceClassification(
                    classification="unresolved_path_sensitive",
                    abs_diff=0.06,
                    same_path=False,
                    cpp_path_flipped_on_1ulp=True,
                    cpp_1ulp_matched_torch_path=False,
                    torch_1ulp_matched_cpp_path=False,
                    agreeing_probe_max_diff=None,
                    probes=[],
                    torch_path_flipped_on_1ulp=False,
                    any_nonfinite_probe=False,
                ),
                snap,
            )

        fuzz_driver._evaluate_channel_comparison(
            case_label="unresolved_case",
            family="periodic_loop",
            bkey="cpu/torch",
            ch=0,
            channels=1,
            samples=1128,
            val=0.31,
            cpp_r=cpp_r,
            abs_tol=1e-6,
            verify_path=True,
            verify_paths_enabled=True,
            mono_path_eval_fn=lambda: protocol.EvalSnapshot(0.31, 9, p_torch),
            classify_fn=fake_classify,
            input_hashes_fn=lambda: ("1" * 64, "2" * 64, "3" * 64),
            bstat=bstat,
            stats=stats,
        )
        self.assertEqual(bstat["unresolved_path_sensitive"], 1)
        self.assertEqual(bstat["dtw_tie_flips"], 0)
        self.assertEqual(fuzz_driver._count_stage_failures(stats), 1)
        self.assertEqual(stats["above_threshold_divergences"][0]["classification"], "unresolved_path_sensitive")

    def test_stereo_mono_replay_mismatch_fails_loudly_and_blocks_witness_association(self):
        p_cpp = "a" * 64
        cpp_r = self._cpp_result(0.25, p_cpp)
        stats = fuzz_driver._new_stats()
        bstat = stats["by_backend"].setdefault("cuda/cuda_fused", fuzz_driver._new_backend_stats())

        # Batched stereo channel returned 0.2500001, but standalone mono replay returned 0.26.
        batched_val = protocol.nextafter_f32(0.25, +1)
        fuzz_driver._evaluate_channel_comparison(
            case_label="stereo_replay_bug",
            family="multi_sine",
            bkey="cuda/cuda_fused",
            ch=1,
            channels=2,
            samples=4096,
            val=batched_val,
            cpp_r=cpp_r,
            abs_tol=1e-6,
            verify_path=True,
            verify_paths_enabled=True,
            mono_path_eval_fn=lambda: protocol.EvalSnapshot(0.26, 8, p_cpp),
            classify_fn=lambda snap: self.fail("should fail before divergence classification"),
            input_hashes_fn=lambda: ("1" * 64, "2" * 64, "3" * 64),
            bstat=bstat,
            stats=stats,
        )
        self.assertEqual(bstat["stereo_mono_replay_mismatches"], 1)
        self.assertEqual(stats["stereo_mono_replay_mismatches"], 1)
        self.assertEqual(len(stats["non_bit_exact_witnesses"]), 0)
        self.assertEqual(stats["above_threshold_divergences"][0]["classification"], "stereo_mono_replay_mismatch")
        self.assertEqual(fuzz_driver._count_stage_failures(stats), 1)
        # The channel still appears in the path-coverage totals.
        for totals in (bstat, stats):
            self.assertEqual((totals["paths_checked"], totals["paths_skipped"]), (0, 1))

    def test_eager_vs_fused_parity_never_mislabeled_as_stereo_reduction_mismatch(self):
        self.assertEqual(
            fuzz_driver._expected_public_backend("cuda", 4096, has_cuda_fused=True),
            "cuda_fused",
        )
        self.assertEqual(
            fuzz_driver._expected_public_backend("cuda", 4095, has_cuda_fused=True),
            "torch",
        )
        self.assertEqual(
            fuzz_driver._expected_public_backend("cpu", 8192, has_cuda_fused=True),
            "torch",
        )

        # Case 1: CUDA forced eager ('torch') vs public auto ('cuda_fused') at T=4096 with 1-ULP drift.
        # Must NOT produce stereo_reduction_mismatch.
        pub_vals = [0.25, 0.50]
        eager_vals = [protocol.nextafter_f32(0.25, +1), 0.50]
        exp_mean = fuzz_driver._f32_round(sum(pub_vals) / 2.0)
        exp_rms = fuzz_driver._f32_round(math.sqrt(sum(x * x for x in pub_vals) / 2.0))
        findings_small = fuzz_driver._check_stereo_and_backend_parity(
            case_label="cuda_eager_vs_fused_small",
            family="multi_sine",
            dev="cuda",
            bkn="torch",
            samples=4096,
            channels=2,
            got_vals=eager_vals,
            public_none_vals=pub_vals,
            public_mean=exp_mean,
            public_rms=exp_rms,
            expected_public_backend="cuda_fused",
            abs_tol=1e-6,
        )
        self.assertEqual(findings_small, [])

        # Case 2: Larger drift (> abs_tol) between eager and fused -> eager_vs_fused_backend_mismatch
        # (NEVER stereo_reduction_mismatch).
        findings_large = fuzz_driver._check_stereo_and_backend_parity(
            case_label="cuda_eager_vs_fused_large",
            family="multi_sine",
            dev="cuda",
            bkn="torch",
            samples=4096,
            channels=2,
            got_vals=[0.26, 0.50],
            public_none_vals=pub_vals,
            public_mean=exp_mean,
            public_rms=exp_rms,
            expected_public_backend="cuda_fused",
            abs_tol=1e-6,
        )
        self.assertEqual(len(findings_large), 1)
        self.assertEqual(findings_large[0]["classification"], "eager_vs_fused_backend_mismatch")
        self.assertEqual(findings_large[0]["compared_backends"], ["cuda/torch", "cuda/cuda_fused"])

        # Case 3: Genuine same-backend stereo mismatch -> stereo_reduction_mismatch.
        findings_same = fuzz_driver._check_stereo_and_backend_parity(
            case_label="cuda_fused_stereo_bug",
            family="multi_sine",
            dev="cuda",
            bkn="cuda_fused",
            samples=4096,
            channels=2,
            got_vals=[0.26, 0.50],
            public_none_vals=pub_vals,
            public_mean=exp_mean,
            public_rms=exp_rms,
            expected_public_backend="cuda_fused",
            abs_tol=1e-6,
        )
        self.assertEqual(len(findings_same), 1)
        self.assertEqual(findings_same[0]["classification"], "stereo_reduction_mismatch")

        # Case 4: a wrong public mean is seen by both CUDA passes and reported once.
        reported = [
            finding
            for bkn in ("cuda_fused", "torch")
            for finding in fuzz_driver._check_stereo_and_backend_parity(
                case_label="cuda_reduction_bug",
                family="multi_sine",
                dev="cuda",
                bkn=bkn,
                samples=4096,
                channels=2,
                got_vals=pub_vals,
                public_none_vals=pub_vals,
                public_mean=exp_mean + 0.25,
                public_rms=exp_rms,
                expected_public_backend="cuda_fused",
                abs_tol=1e-6,
            )
        ]
        self.assertEqual(
            [(f["backend"], f["reason"]) for f in reported],
            [("cuda/cuda_fused", "reduction_formula_mismatch")],
        )


class PlantedFmadControlTests(unittest.TestCase):
    def test_nvrtc_flag_patcher_counts_exact_replacements(self):
        patched, count = fuzz_driver._patch_nvrtc_fmad_flags(
            [b"--gpu-architecture=sm_89", b"--fmad=false"]
        )
        self.assertEqual(count, 1)
        self.assertEqual(patched, [b"--gpu-architecture=sm_89", b"--fmad=true"])

        patched_none, count_none = fuzz_driver._patch_nvrtc_fmad_flags([b"--gpu-architecture=sm_89"])
        self.assertEqual(count_none, 0)
        self.assertEqual(patched_none, [b"--gpu-architecture=sm_89"])

    def test_planted_negative_control_rejects_preexisting_cpp_gap_when_fmad_equals_clean(self):
        # Even with a huge 0.05 gap vs C++, fmad_val == clean_val MUST return None (never pass!).
        witness = fuzz_driver._evaluate_fmad_control_step(
            clean_val=0.25,
            mutated_val=0.25,
            cpp_dist=0.30,
            samples=2048,
            seed=7,
            amp=0.8,
            nvrtc_compile_calls=1,
            nvrtc_fmad_flags_replaced=1,
            require_flag_substitution=True,
        )
        self.assertIsNone(witness)

    def test_planted_negative_control_requires_verified_nvrtc_flag_substitution_and_valid_witness(self):
        with self.assertRaisesRegex(RuntimeError, "substitution"):
            fuzz_driver._evaluate_fmad_control_step(
                clean_val=0.25,
                mutated_val=0.25001,
                cpp_dist=0.25,
                samples=2048,
                seed=7,
                amp=0.8,
                nvrtc_compile_calls=0,
                nvrtc_fmad_flags_replaced=0,
                require_flag_substitution=True,
            )

        with self.assertRaisesRegex(RuntimeError, "substitution"):
            fuzz_driver._evaluate_fmad_control_step(
                clean_val=0.25,
                mutated_val=0.25001,
                cpp_dist=0.25,
                samples=2048,
                seed=7,
                amp=0.8,
                nvrtc_compile_calls=1,
                nvrtc_fmad_flags_replaced=0,
                require_flag_substitution=True,
            )

        # Positive control produces a non-empty structured witness passing validation.
        good = fuzz_driver._evaluate_fmad_control_step(
            clean_val=0.25,
            mutated_val=protocol.nextafter_f32(0.25, +1),
            cpp_dist=0.25,
            samples=2048,
            seed=7,
            amp=0.8,
            nvrtc_compile_calls=1,
            nvrtc_fmad_flags_replaced=1,
            require_flag_substitution=True,
        )
        self.assertIsNotNone(good)
        assert good is not None
        fuzz_driver._validate_fmad_witness(good)

        # Empty or malformed witnesses must fail validation.
        with self.assertRaises(AssertionError):
            fuzz_driver._validate_fmad_witness({})
        bad_same_hex = dict(good, fmad_true_cuda_fused_hex=good["clean_cuda_fused_hex"])
        with self.assertRaises(AssertionError):
            fuzz_driver._validate_fmad_witness(bad_same_hex)
        bad_flags = dict(good, nvrtc_fmad_flags_replaced=0)
        with self.assertRaises(AssertionError):
            fuzz_driver._validate_fmad_witness(bad_flags)

    def test_noop_meta_control_passes_on_unchanged_kernel_and_fails_on_false_trigger(self):
        # Unchanged kernel returns identical values even with pre-existing C++ gap -> passes.
        rep = fuzz_driver._run_fmad_noop_meta_control(
            lambda s, sd, a: (0.25, 0.25, 0.40, 1, 0),
            cases=((1128, 1, 0.7), (4096, 2, 0.8)),
        )
        self.assertTrue(rep["passed"])
        self.assertEqual(rep["cases_checked"], 2)

        # Planted negative control: unchanged kernel produces differing output -> meta-control fails!
        with self.assertRaisesRegex(AssertionError, "falsely triggered"):
            fuzz_driver._run_fmad_noop_meta_control(
                lambda s, sd, a: (0.25, 0.26, 0.25, 1, 0),
                cases=((1128, 1, 0.7),),
            )

        # Planted negative control: cache wasn't cleared (compile_calls == 0) -> meta-control fails!
        with self.assertRaisesRegex(AssertionError, "did not recompile"):
            fuzz_driver._run_fmad_noop_meta_control(
                lambda s, sd, a: (0.25, 0.25, 0.25, 0, 0),
                cases=((1128, 1, 0.7),),
            )


class WorkerBoundsEofCleanupAndRestartTests(unittest.TestCase):
    def _cmd(self, mode: str = "normal") -> list[str]:
        return [sys.executable, "-u", "-c", FAULT_MOCK_WORKER, mode]

    def test_read_bounded_tail_seeks_near_eof_without_reading_full_file(self):
        # Verify source uses seek and does not call read_bytes inside read_bounded_tail.
        src = (HARNESS / "protocol.py").read_text(encoding="utf-8")
        tree = ast.parse(src, filename="protocol.py")
        fn = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "read_bounded_tail"
        )
        fn_src = ast.get_source_segment(src, fn) or ""
        self.assertNotIn("read_bytes", fn_src)
        self.assertIn("seek", fn_src)

        with tempfile.TemporaryDirectory() as tmp:
            big = Path(tmp) / "huge_stderr.log"
            with big.open("wb") as fh:
                fh.write(b"X" * (2 * 1024 * 1024))
                fh.write(b"TAIL_MARKER_12345")
            tail = protocol.read_bounded_tail(big, max_chars=32)
            self.assertEqual(len(tail), 32)
            self.assertTrue(tail.endswith("TAIL_MARKER_12345"))
            self.assertEqual(protocol.read_bounded_tail(Path(tmp) / "missing.log"), "")
            self.assertEqual(protocol.read_bounded_tail(big, max_chars=0), "")

    def test_truncated_eof_oversized_stdout_and_mid_execution_stderr_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            with protocol.PersistentPyohrliWorker(
                self._cmd("normal"),
                cwd=cwd,
                eval_timeout_s=5.0,
                max_stderr_bytes=512,
                max_stdout_line_bytes=256,
            ) as worker:
                # 1. Truncated EOF line without trailing newline must be rejected.
                with self.assertRaisesRegex(protocol.ProtocolError, "Truncated line at unexpected EOF"):
                    worker.eval_f32_files(cwd / "truncated-eof.f32", cwd / "e.f32", 64)
                self.assertEqual(worker.unexpected_restart_count, 1)

                # 2. Oversized stdout line exceeding max_stdout_line_bytes must be rejected.
                with self.assertRaisesRegex(protocol.ProtocolError, "exceeded 256 bytes"):
                    worker.eval_f32_files(cwd / "oversized-stdout.f32", cwd / "e.f32", 64)
                self.assertEqual(worker.unexpected_restart_count, 2)

                # 3. Runaway stderr during stalled execution must abort quickly (well before 5s timeout).
                t0 = time.monotonic()
                with self.assertRaises(protocol.WorkerStderrLimitError):
                    worker.eval_f32_files(cwd / "runaway-stderr-stall.f32", cwd / "e.f32", 64)
                elapsed = time.monotonic() - t0
                self.assertLess(elapsed, 2.0)
                self.assertEqual(worker.unexpected_restart_count, 3)

                # 4. Soft stderr cap (between max_stderr_bytes and 2*max_stderr_bytes) while stalled
                #    must also abort promptly during execution.
                t1 = time.monotonic()
                with self.assertRaises(protocol.WorkerStderrLimitError):
                    worker.eval_f32_files(cwd / "soft-stderr-stall.f32", cwd / "e.f32", 64)
                self.assertLess(time.monotonic() - t1, 2.0)
                self.assertEqual(worker.unexpected_restart_count, 4)

                # Worker recovered cleanly after all four faults.
                ok = worker.eval_f32_files(cwd / "ok.f32", cwd / "e.f32", 64)
                self.assertEqual(ok.path_len, 1)

    def test_base_exception_cleanup_reaps_process_and_unlinks_temp_file(self):
        # 1. KeyboardInterrupt during start() must kill proc and unlink temp stderr file.
        worker = protocol.PersistentPyohrliWorker(self._cmd("stall-before-ready"))
        captured_path: list[Path] = []
        captured_proc: list[subprocess.Popen] = []

        def interrupt_read(*args, **kwargs):
            if worker._stderr_path is not None:
                captured_path.append(worker._stderr_path)
            if worker._proc is not None:
                captured_proc.append(worker._proc)
            raise KeyboardInterrupt("simulated interrupt during start")

        with mock.patch.object(protocol, "_readline_with_timeout", side_effect=interrupt_read):
            with self.assertRaises(KeyboardInterrupt):
                worker.start()

        self.assertIsNone(worker._proc)
        self.assertIsNone(worker._stderr_path)
        self.assertEqual(len(captured_path), 1)
        self.assertFalse(captured_path[0].exists())
        self.assertEqual(len(captured_proc), 1)
        self.assertIsNotNone(captured_proc[0].poll())

        # 2. KeyboardInterrupt during _send_and_receive() (even without context manager)
        #    must kill proc and unlink temp stderr file.
        worker2 = protocol.PersistentPyohrliWorker(self._cmd("normal"))
        worker2.start()
        stderr_path2 = worker2._stderr_path
        proc2 = worker2._proc
        assert stderr_path2 is not None and proc2 is not None
        self.assertTrue(stderr_path2.exists())
        with mock.patch.object(
            protocol, "_readline_with_timeout", side_effect=KeyboardInterrupt("simulated eval interrupt")
        ):
            with self.assertRaises(KeyboardInterrupt):
                worker2.eval_f32_files(Path("stall-after-req.f32"), Path("e.f32"), 64)
        self.assertIsNone(worker2._proc)
        self.assertIsNone(worker2._stderr_path)
        self.assertFalse(stderr_path2.exists())
        self.assertIsNotNone(proc2.poll())

    def test_dead_worker_reaped_restarted_and_recorded_between_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            with protocol.PersistentPyohrliWorker(self._cmd("normal"), cwd=cwd) as worker:
                worker.eval_f32_files(cwd / "a.f32", cwd / "b.f32", 64)
                assert worker._proc is not None and worker._stderr_path is not None
                first_pid = worker._proc.pid
                first_stderr = worker._stderr_path

                # Kill worker externally between requests, leaving self._proc non-None.
                worker._proc.kill()
                worker._proc.wait(timeout=5.0)
                self.assertIsNotNone(worker._proc.poll())

                # Next request must cleanly reap, clear, restart, and record unexpected restart.
                res = worker.eval_f32_files(cwd / "a.f32", cwd / "b.f32", 64)
                self.assertEqual(res.path_len, 1)
                assert worker._proc is not None
                self.assertNotEqual(worker._proc.pid, first_pid)
                self.assertFalse(first_stderr.exists())
                self.assertEqual(worker.restart_count, 1)
                self.assertEqual(worker.unexpected_restart_count, 1)
                self.assertTrue(worker.unexpected_restart_reasons[-1].startswith("unexpected-exit:rc="))


class WitnessConfidentialityBoundaryTests(unittest.TestCase):
    def _cmd(self, mode: str) -> list[str]:
        return [sys.executable, "-u", "-c", FAULT_MOCK_WORKER, mode]

    def test_protocol_exceptions_never_dump_raw_worker_stderr_or_witness_payloads(self):
        # 1. Startup ProtocolError must not include raw worker stderr canary.
        with self.assertRaises(protocol.ProtocolError) as ctx:
            with protocol.PersistentPyohrliWorker(self._cmd("bad-ready-with-secret-stderr")):
                pass
        msg = str(ctx.exception)
        self.assertNotIn("SECRET_STDERR_CANARY_98765", msg)
        self.assertIn("stderr_bytes=", msg)

        # 2. WorkerEvalError str() must not include raw stderr or raw worker message.
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            with protocol.PersistentPyohrliWorker(self._cmd("normal"), cwd=cwd) as worker:
                with self.assertRaises(protocol.WorkerEvalError) as eval_ctx:
                    worker.eval_f32_files(cwd / "secret-err.f32", cwd / "e.f32", 64)
                eval_msg = str(eval_ctx.exception)
                self.assertNotIn("SECRET_EVAL_STDERR_424242", eval_msg)
                self.assertNotIn("SECRET_WORKER_MSG_111", eval_msg)
                self.assertGreater(eval_ctx.exception.stderr_bytes, 0)

    def test_private_file_writer_enforces_0o600_and_rejects_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "private_report.json"
            # Pre-create with overly broad permissions to confirm fchmod tightens it.
            target.write_text("old", encoding="utf-8")
            os.chmod(target, 0o644)
            protocol.write_private_text(target, '{"ok": true}\n')
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)
            self.assertEqual(target.read_text(encoding="utf-8"), '{"ok": true}\n')

            if hasattr(os, "O_NOFOLLOW"):
                link = Path(tmp) / "symlink.json"
                link.symlink_to(target)
                with self.assertRaises(OSError):
                    protocol.write_private_text(link, "nope")

    def test_fuzz_driver_stdout_is_summary_only_while_private_output_holds_witnesses(self):
        report = {
            "harness_role": "discovery_tooling",
            "environment": {"scorer_commit": "0" * 40},
            "mode": "all",
            "triage_abs_threshold": 1e-6,
            "abs_tol": 1e-6,
            "total_channel_evals": 10,
            "non_bit_exact_count": 1,
            "paths_checked": 10,
            "paths_matched": 9,
            "within_tol_path_mismatches": 1,
            "paths_skipped": 0,
            "total_wall_seconds": 1.23,
            "non_bit_exact_witnesses": [
                {"case_label": "SECRET_NBE_CASE_CANARY", "input_sha256": "SECRET_INPUT_SHA_CANARY"}
            ],
            "planted_controls": {
                "summary": {"differential_vs_google_cpp": {"caught": 2, "total": 2}},
                "planted_bias_1e4": {
                    "control_kind": "differential_vs_google_cpp",
                    "caught_and_shrunk": True,
                    "witness": {"seed": 99999, "case": "SECRET_CONTROL_WITNESS_CANARY"},
                },
            },
            "adversarial": {
                "cases": 1,
                "non_bit_exact_count": 1,
                "paths_checked": 1,
                "paths_matched": 0,
                "within_tol_path_mismatches": 1,
                "paths_skipped": 0,
                "stereo_reduction_mismatches": 0,
                "eager_vs_fused_backend_mismatches": 0,
                "stereo_mono_replay_mismatches": 0,
                "by_family": {"silence_plateau": 1},
                "by_backend": {"cpu/torch": fuzz_driver._new_backend_stats()},
                "tie_flip_samples": [{"case": "SECRET_TIE_CANARY"}],
                "above_threshold_divergences": [
                    {"case": "SECRET_DIV_CASE_CANARY", "probes": [{"label": "SECRET_PROBE_CANARY"}]}
                ],
                "seconds": 0.5,
            },
            "worker_metrics": {
                "eval_count": 10,
                "restart_count": 0,
                "restart_reasons": [],
                "unexpected_restart_count": 0,
                "unexpected_restart_reasons": [],
                "stderr_bytes_peak": 0,
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            priv_path = Path(tmp) / "witnesses.json"
            buf = io.StringIO()
            summary = fuzz_driver._write_report_and_print_summary(
                report,
                output_json=priv_path,
                print_witnesses_unsafe=False,
                stream=buf,
            )
            stdout_text = buf.getvalue()
            for canary in (
                "SECRET_NBE_CASE_CANARY",
                "SECRET_INPUT_SHA_CANARY",
                "SECRET_CONTROL_WITNESS_CANARY",
                "SECRET_TIE_CANARY",
                "SECRET_DIV_CASE_CANARY",
                "SECRET_PROBE_CANARY",
            ):
                self.assertNotIn(canary, stdout_text)
            self.assertTrue(summary["witnesses_redacted"])
            self.assertTrue(summary["private_report_written"])
            self.assertRegex(summary["private_report_sha256"], r"^[0-9a-f]{64}$")

            # Private file has 0o600 permissions and full unredacted payload matching digest.
            self.assertEqual(stat.S_IMODE(priv_path.stat().st_mode), 0o600)
            raw_priv = priv_path.read_text(encoding="utf-8")
            self.assertEqual(
                hashlib.sha256(raw_priv.encode("utf-8")).hexdigest(),
                summary["private_report_sha256"],
            )
            self.assertIn("SECRET_DIV_CASE_CANARY", raw_priv)

    def test_modal_driver_args_never_enable_unsafe_witness_printing_and_line_sanitizer_bounds(self):
        args = modal_fuzz.parse_args([])
        driver_args = modal_fuzz.build_driver_args(args, "a" * 40, staged_source_sha256="b" * 64)
        self.assertNotIn("--print-witnesses-unsafe", driver_args)
        self.assertIn("--output-json", driver_args)
        self.assertIn("--staged-source-sha256", driver_args)

        huge_line = "X" * 10000 + "\n"
        sanitized = modal_fuzz.sanitize_modal_output_line(huge_line, max_line_chars=256)
        self.assertLessEqual(len(sanitized), 256)
        self.assertTrue(sanitized.endswith("\n"))
        self.assertIn("truncated 10001 chars", sanitized)

        hostile = "\x1b[31mred\x1b[0m\x1b]0;title\x07\x1b]8;;u\x1b\\\r\x08\x9b\ta\n"
        self.assertEqual(modal_fuzz.sanitize_modal_output_line(hostile), "red\ta\n")


class ModalStagingProvenanceAndCliValidationTests(unittest.TestCase):
    def _init_temp_git_repo(self, repo: Path) -> tuple[str, str]:
        def git(*args: str) -> str:
            return subprocess.run(
                ["git", *args],
                cwd=repo,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()

        git("init", "-q")
        git("config", "user.name", "Test User")
        git("config", "user.email", "test@example.com")
        git("config", "commit.gpgsign", "false")
        (repo / "src").mkdir(parents=True)
        (repo / "src" / "scorer.py").write_text("VERSION = 1\n", encoding="utf-8")
        (repo / "tools" / "pyohrli_fuzz").mkdir(parents=True)
        (repo / "tools" / "pyohrli_fuzz" / "worker.cc").write_text("// v1\n", encoding="utf-8")
        git("add", "-A")
        git("commit", "-q", "-m", "commit 1")
        c1 = git("rev-parse", "HEAD")

        (repo / "src" / "scorer.py").write_text("VERSION = 2\n", encoding="utf-8")
        (repo / "tools" / "pyohrli_fuzz" / "worker.cc").write_text("// v2\n", encoding="utf-8")
        git("add", "-A")
        git("commit", "-q", "-m", "commit 2")
        c2 = git("rev-parse", "HEAD")
        return c1, c2

    def test_upfront_cli_validation_rejects_incompatible_flags_and_missing_git_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = base / "repo"
            repo.mkdir()
            c1, c2 = self._init_temp_git_repo(repo)

            # 1. --verify-repo without --local-repo (no git metadata in git-archive staging) rejected.
            args_verify_only = modal_fuzz.parse_args(["--verify-repo"])
            with self.assertRaisesRegex(ValueError, "--verify-repo requires valid git metadata"):
                modal_fuzz.validate_cli_args(args_verify_only, repo_root=repo)

            # 2. --local-repo combined with non-HEAD --scorer-commit rejected upfront.
            args_mismatch = modal_fuzz.parse_args(["--local-repo", "--scorer-commit", c1])
            with self.assertRaisesRegex(ValueError, "bound to HEAD"):
                modal_fuzz.validate_cli_args(args_mismatch, repo_root=repo)

            # 3. Non-git directory rejected upfront.
            nongit = base / "nongit"
            nongit.mkdir()
            args_default = modal_fuzz.parse_args([])
            with self.assertRaisesRegex(ValueError, "lacks valid git metadata"):
                modal_fuzz.validate_cli_args(args_default, repo_root=nongit)

            # 4. --local-repo with dirty tracked file outside allowed overlay paths rejected.
            (repo / "src" / "scorer.py").write_text("VERSION = 999\n", encoding="utf-8")
            args_local = modal_fuzz.parse_args(["--local-repo"])
            with self.assertRaisesRegex(ValueError, "dirty working tree paths outside allowed"):
                modal_fuzz.validate_cli_args(args_local, repo_root=repo)

            # Restore clean working tree; valid --local-repo at HEAD succeeds.
            (repo / "src" / "scorer.py").write_text("VERSION = 2\n", encoding="utf-8")
            self.assertEqual(modal_fuzz.validate_cli_args(args_local, repo_root=repo), c2)

    def test_unresolvable_scorer_commit_exits_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            self._init_temp_git_repo(repo)
            args = modal_fuzz.parse_args(["--scorer-commit", "no-such-revision"])
            with self.assertRaisesRegex(ValueError, "Cannot resolve commit"):
                modal_fuzz.validate_cli_args(args, repo_root=repo)

    def test_tree_digest_covers_modes_and_does_not_follow_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            tree, outside = base / "tree", base / "outside"
            tree.mkdir()
            outside.write_text("one\n", encoding="utf-8")
            (tree / "run").write_text("one\n", encoding="utf-8")
            (tree / "link").symlink_to(outside)
            digest = modal_fuzz.compute_tree_sha256(tree)
            outside.write_text("two\n", encoding="utf-8")
            self.assertEqual(modal_fuzz.compute_tree_sha256(tree), digest)
            (tree / "run").chmod(0o755)
            self.assertNotEqual(modal_fuzz.compute_tree_sha256(tree), digest)
            (tree / "run").chmod(0o644)
            self.assertEqual(modal_fuzz.compute_tree_sha256(tree), digest)
            (tree / "link").unlink()
            (tree / "link").write_text("one\n", encoding="utf-8")
            self.assertNotEqual(modal_fuzz.compute_tree_sha256(tree), digest)

    def test_staging_refuses_links_to_files_the_digest_does_not_cover(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = base / "repo"
            repo.mkdir()
            self._init_temp_git_repo(repo)
            outside = base / "outside"
            outside.write_text("private\n", encoding="utf-8")
            link = repo / "tools" / "pyohrli_fuzz" / "link"
            cached = link.parent / "__pycache__" / "cached"
            cached.parent.mkdir()
            cached.write_text("unhashed\n", encoding="utf-8")

            validate = functools.partial(modal_fuzz.validate_cli_args, repo_root=repo)
            stage = functools.partial(modal_fuzz.stage_inputs, repo_root=repo)
            with (
                mock.patch.object(modal_fuzz, "validate_cli_args", validate),
                mock.patch.object(modal_fuzz, "stage_inputs", stage),
                mock.patch("sys.stdout", new_callable=io.StringIO),
                mock.patch("sys.stderr", new_callable=io.StringIO),
            ):
                for flag, (target, code) in itertools.product(("--local-harness", "--local-repo"), (
                    ("worker.cc", 0),
                    (outside, 2),
                    ("../../../outside", 2),
                    ("__pycache__/cached", 2),
                    ("missing", 2),
                )):
                    with self.subTest(flag=flag, target=str(target)):
                        link.unlink(missing_ok=True)
                        link.symlink_to(target)
                        self.assertEqual(modal_fuzz.main([flag]), code)

                # A committed link reaches the stage through git archive.
                link.unlink()
                (repo / "src" / "link").symlink_to(outside)
                subprocess.run(["git", "add", "src/link"], cwd=repo, check=True)
                subprocess.run(["git", "commit", "-q", "-m", "link"], cwd=repo, check=True)
                self.assertEqual(modal_fuzz.main([]), 2)

    def test_staging_never_writes_through_a_linked_folder(self):
        for inside in (False, True):
            with self.subTest(inside=inside):
                self._check_a_linked_folder(inside)

    def _check_a_linked_folder(self, inside):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo, stage = base / "repo", base / "stage"
            repo.mkdir()
            self._init_temp_git_repo(repo)
            # The link names another folder of the commit, or one outside it.
            target = repo / "src" / "other" if inside else base / "outside"
            target.mkdir()
            (target / "changed").write_text("private\n", encoding="utf-8")
            folder = repo / "tools" / "pyohrli_fuzz" / "folder"
            folder.symlink_to(Path("../../src/other") if inside else target)
            subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "link"], cwd=repo, check=True)
            head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, check=True, capture_output=True,
                                  text=True).stdout.strip()
            folder.unlink()
            folder.mkdir()
            (folder / "changed").write_text("ours\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "its folder is a link in the commit"):
                modal_fuzz.stage_inputs(stage, scorer_commit=head, local_harness=False, local_repo=True,
                                        verify_repo=False, repo_root=repo)
            staged = stage / "repo" / "src" / "other" if inside else target
            self.assertEqual((staged / "changed").read_text(), "private\n")

    def test_stage_inputs_binds_to_scorer_commit_and_records_deterministic_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = base / "repo"
            repo.mkdir()
            c1, c2 = self._init_temp_git_repo(repo)

            # 1. Staging c1 exports exact c1 (not HEAD c2), excludes .git, records digest.
            stage1 = base / "stage1"
            prov1 = modal_fuzz.stage_inputs(
                stage1,
                scorer_commit=c1,
                local_harness=False,
                local_repo=False,
                verify_repo=False,
                repo_root=repo,
            )
            self.assertEqual(prov1.scorer_commit, c1)
            self.assertFalse(prov1.includes_git_metadata)
            self.assertFalse((stage1 / "repo" / ".git").exists())
            self.assertEqual((stage1 / "repo" / "src" / "scorer.py").read_text(), "VERSION = 1\n")
            self.assertRegex(prov1.staged_source_sha256, r"^[0-9a-f]{64}$")
            saved = json.loads((stage1 / "staging_provenance.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["staged_source_sha256"], prov1.staged_source_sha256)

            # Re-staging c1 produces identical deterministic digest; c2 produces distinct digest.
            stage1b = base / "stage1b"
            prov1b = modal_fuzz.stage_inputs(
                stage1b,
                scorer_commit=c1,
                local_harness=False,
                local_repo=False,
                verify_repo=False,
                repo_root=repo,
            )
            self.assertEqual(prov1.staged_source_sha256, prov1b.staged_source_sha256)

            stage2 = base / "stage2"
            prov2 = modal_fuzz.stage_inputs(
                stage2,
                scorer_commit=c2,
                local_harness=False,
                local_repo=False,
                verify_repo=False,
                repo_root=repo,
            )
            self.assertNotEqual(prov1.staged_source_sha256, prov2.staged_source_sha256)
            self.assertEqual((stage2 / "repo" / "src" / "scorer.py").read_text(), "VERSION = 2\n")

            # 2. --local-repo without --verify-repo does NOT copy .git, records allowed overlay.
            (repo / "tools" / "pyohrli_fuzz" / "worker.cc").write_text("// local edit\n", encoding="utf-8")
            stage_local = base / "stage_local"
            prov_local = modal_fuzz.stage_inputs(
                stage_local,
                scorer_commit=c2,
                local_harness=True,
                local_repo=True,
                verify_repo=False,
                repo_root=repo,
            )
            self.assertFalse(prov_local.includes_git_metadata)
            self.assertFalse((stage_local / "repo" / ".git").exists())
            self.assertIn("tools/pyohrli_fuzz/worker.cc", prov_local.overlaid_files)
            self.assertNotEqual(prov_local.staged_source_sha256, prov2.staged_source_sha256)

            # 3. --local-repo --verify-repo creates clean detached checkout bound to HEAD,
            #    includes valid .git metadata of that commit alone, and has no remote.
            side = subprocess.run(
                ["git", "-C", str(repo), "commit-tree", f"{c1}^{{tree}}", "-p", c1, "-m", "side"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            subprocess.run(["git", "-C", str(repo), "branch", "side", side], check=True)
            stage_verify = base / "stage_verify"
            prov_verify = modal_fuzz.stage_inputs(
                stage_verify,
                scorer_commit=c2,
                local_harness=True,
                local_repo=True,
                verify_repo=True,
                repo_root=repo,
            )
            self.assertTrue(prov_verify.includes_git_metadata)
            self.assertTrue((stage_verify / "repo" / ".git").exists())
            staged_head = subprocess.run(
                ["git", "-C", str(stage_verify / "repo"), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            self.assertEqual(staged_head, c2)
            remotes = subprocess.run(
                ["git", "-C", str(stage_verify / "repo"), "remote"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            self.assertEqual(remotes, "")
            for other in (c1, side):
                found = subprocess.run(
                    ["git", "-C", str(stage_verify / "repo"), "cat-file", "-e", other],
                    capture_output=True,
                )
                self.assertNotEqual(found.returncode, 0, other)


if __name__ == "__main__":
    unittest.main()
