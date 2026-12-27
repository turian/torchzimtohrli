"""Fast pure-stdlib offline unit tests for tools/pyohrli_fuzz/.

Runs in PR CI (<0.5s) without torch, numpy, hypothesis, modal, or compiled C++.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import math
import re
from pathlib import Path
import struct
import sys
import tempfile
import textwrap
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


protocol = _load("pyohrli_fuzz_protocol_under_test", HARNESS / "protocol.py")
modal_fuzz = _load("pyohrli_fuzz_modal_under_test", HARNESS / "modal_fuzz.py")


MOCK_WORKER_CODE = textwrap.dedent(r"""
import hashlib, os, struct, sys, time

mode = sys.argv[1]
ready_target = sys.argv[2] if len(sys.argv) > 2 else "SSE2"
stderr_spam = int(sys.argv[3]) if len(sys.argv) > 3 else 0
commit = sys.argv[4] if len(sys.argv) > 4 else "bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94"

sys.stdout.write(f"READY\t{ready_target}\t0x4000\t0x4000\tgcc-14.2.0\t{commit}\n")
sys.stdout.flush()

acc = 0.0
for raw in sys.stdin:
    line = raw.rstrip("\r\n")
    if not line:
        continue
    parts = line.split("\t")
    cmd = parts[0]
    req_id = parts[1] if len(parts) >= 2 else ""
    if stderr_spam > 0:
        sys.stderr.write("W" * stderr_spam + "\n")
        sys.stderr.flush()
    if cmd == "QUIT":
        sys.stdout.write(f"BYE\t{req_id}\n")
        sys.stdout.flush()
        break
    if cmd == "PING":
        sys.stdout.write(f"PONG\t{req_id}\n")
        sys.stdout.flush()
        continue
    if cmd in ("EVAL", "VERIFY_DISTANCE"):
        ref_path, est_path, n_str = parts[2], parts[3], parts[4]
        if "trigger-error" in ref_path:
            sys.stdout.write(f"ERR\t{req_id}\tworker:io\tCannot open file\n")
            sys.stdout.flush()
            continue
        if "trigger-mismatch" in ref_path:
            p = hashlib.sha256(b"").hexdigest()
            sys.stdout.write(f"OK\twrong-req\t00000000\t0000000000000000\t0\t{p}\t0\n")
            sys.stdout.flush()
            continue
        if "trigger-timeout" in ref_path:
            time.sleep(5.0)
            continue
        if "trigger-eof" in ref_path:
            sys.exit(0)
        n = int(n_str)
        base = (sum(ord(c) for c in os.path.basename(ref_path)) % 100) / 100.0
        if mode == "leaky":
            acc += 1e-3
            dist = base + acc
        else:
            dist = base
        f32_hex = struct.pack(">f", dist).hex()
        f32_val = struct.unpack(">f", bytes.fromhex(f32_hex))[0]
        f64_hex = struct.pack(">d", float(f32_val)).hex()
        steps = max(1, (n + 563) // 564)
        h = hashlib.sha256()
        for i in range(steps):
            h.update(struct.pack("<2I", i, i))
        sys.stdout.write(f"OK\t{req_id}\t{f32_hex}\t{f64_hex}\t{steps}\t{h.hexdigest()}\t{steps}\n")
        sys.stdout.flush()
""")


class ProtocolCodecAndHandshakeTests(unittest.TestCase):
    def test_ieee754_hex_codecs_roundtrip_and_reject_malformed(self):
        for val, exp32, exp64 in (
            (0.0, "00000000", "0000000000000000"),
            (-0.0, "80000000", "8000000000000000"),
            (1.0, "3f800000", "3ff0000000000000"),
            (-0.25, "be800000", "bfd0000000000000"),
        ):
            self.assertEqual(protocol.float32_to_hex(val), exp32)
            self.assertEqual(protocol.float64_to_hex(val), exp64)
            self.assertEqual(protocol.float32_to_hex(protocol.hex_to_float32(exp32)), exp32)
            self.assertEqual(protocol.float64_to_hex(protocol.hex_to_float64(exp64)), exp64)

        for bad in ("", "0000", "0" * 7, "0" * 9, "zzzzzzzz", "3f80000g"):
            with self.subTest(bad32=bad), self.assertRaises(protocol.ProtocolError):
                protocol.hex_to_float32(bad)
        for bad in ("", "0" * 8, "0" * 15, "0" * 17, "z" * 16):
            with self.subTest(bad64=bad), self.assertRaises(protocol.ProtocolError):
                protocol.hex_to_float64(bad)

    def test_hash_alignment_path_matches_packed_little_endian_uint32(self):
        pairs = [(0, 0), (1, 1), (2, 1), (2, 2)]
        raw = b"".join(struct.pack("<2I", a, b) for a, b in pairs)
        self.assertEqual(protocol.hash_alignment_path(pairs), hashlib.sha256(raw).hexdigest())
        self.assertEqual(protocol.hash_alignment_path([]), hashlib.sha256(b"").hexdigest())
        with self.assertRaises(ValueError):
            protocol.hash_alignment_path([(-1, 0)])

    def test_ready_handshake_accepts_sse2_and_fails_closed_on_non_sse2(self):
        commit = protocol.GOOGLE_ZIMTOHRLI_COMMIT
        info = protocol.parse_ready_line(
            f"READY\tSSE2\t0x4000\t0x4000\tgcc-14.2.0\t{commit}\n"
        )
        self.assertEqual(info.hwy_target, "SSE2")
        self.assertEqual(info.hwy_static_hex, "0x4000")
        self.assertEqual(info.hwy_targets_hex, "0x4000")
        self.assertEqual(info.google_commit, commit)

        # Startup SSE2 check failure controls.
        for wrong_target in ("AVX2", "AVX3", "SSSE3", "SSE4", "SCALAR", "EMU128"):
            with self.subTest(wrong_target=wrong_target):
                with self.assertRaisesRegex(
                    protocol.ProtocolError,
                    r"Unexpected Highway static target: expected 'SSE2'",
                ):
                    protocol.parse_ready_line(
                        f"READY\t{wrong_target}\t0x4000\t0x4000\tgcc-14.2.0\t{commit}\n"
                    )

        # Mismatched static vs targets bitmask must fail.
        with self.assertRaisesRegex(protocol.ProtocolError, "!= HWY_TARGETS"):
            protocol.parse_ready_line(
                f"READY\tSSE2\t0x4000\t0x6000\tgcc-14.2.0\t{commit}\n"
            )

        # Wrong HWY_SSE2 bitmask (even if static == targets) must fail.
        for wrong_mask in ("0x40000000", "0x2000", "0x0"):
            with self.subTest(wrong_mask=wrong_mask):
                with self.assertRaisesRegex(
                    protocol.ProtocolError,
                    r"Unexpected Highway target mask: expected '0x4000'",
                ):
                    protocol.parse_ready_line(
                        f"READY\tSSE2\t{wrong_mask}\t{wrong_mask}\tgcc-14.2.0\t{commit}\n"
                    )

        # Wrong google/zimtohrli commit must fail.
        with self.assertRaisesRegex(protocol.ProtocolError, "Unexpected google/zimtohrli commit"):
            protocol.parse_ready_line(
                f"READY\tSSE2\t0x4000\t0x4000\tgcc-14.2.0\t{'0' * 40}\n"
            )

    def test_ulp_distance_and_non_bit_exact_witness_builder(self):
        self.assertEqual(protocol.float32_ulp_distance("3f800000", "3f800000"), 0)
        self.assertEqual(protocol.float32_ulp_distance("00000000", "80000000"), 0)
        self.assertEqual(protocol.float32_ulp_distance("3f800000", "3f800002"), 2)
        self.assertEqual(protocol.float32_ulp_distance("00000001", "80000001"), 2)
        self.assertIsNone(protocol.float32_ulp_distance("7fc00000", "3f800000"))

        # NSIM ULP distance near d=0 reflects the 1-2 ULP NSIM step rather than
        # the inflated distance ULP count near zero.
        self.assertEqual(protocol.nsim_ulp_distance("00000000", "33800000"), 1)
        self.assertEqual(protocol.nsim_ulp_distance("3ac78800", "3ac78a00"), 1)
        self.assertEqual(protocol.nsim_ulp_distance("37870000", "37880000"), 2)
        self.assertIsNone(protocol.nsim_ulp_distance("7fc00000", "3f800000"))

        p_a = "a" * 64
        p_b = "b" * 64
        witness = protocol.build_non_bit_exact_witness(
            case_label="short_4",
            family="near_identical",
            backend="cpu/torch",
            channel=0,
            samples=229,
            input_sha256="c" * 64,
            ref_sha256="d" * 64,
            est_sha256="e" * 64,
            torch_f32_hex="00000000",
            cpp_f32_hex="33800000",
            torch_path_len=1,
            torch_path_sha256=p_a,
            cpp_path_len=1,
            cpp_path_sha256=p_a,
        )
        self.assertEqual(witness["case_label"], "short_4")
        self.assertEqual(witness["input_sha256"], "c" * 64)
        self.assertEqual(witness["torch_f32_hex"], "00000000")
        self.assertEqual(witness["cpp_f32_hex"], "33800000")
        self.assertEqual(witness["torch_path_sha256"], p_a)
        self.assertEqual(witness["cpp_path_sha256"], p_a)
        self.assertTrue(witness["same_path"])
        self.assertEqual(witness["distance_ulp_diff"], 864026624)
        self.assertEqual(witness["nsim_ulp_diff"], 1)
        self.assertAlmostEqual(witness["abs_diff"], 2**-24)

        nan_witness = protocol.build_non_bit_exact_witness(
            case_label="short_nan",
            family="extreme_dynamic",
            backend="cpu/torch",
            channel=0,
            samples=564,
            input_sha256="c" * 64,
            ref_sha256="d" * 64,
            est_sha256="e" * 64,
            torch_f32_hex="7fc00000",
            cpp_f32_hex="3f000000",
            torch_path_len=1,
            torch_path_sha256=p_a,
            cpp_path_len=1,
            cpp_path_sha256=p_b,
        )
        self.assertIsNone(nan_witness["abs_diff"])
        self.assertIsNone(nan_witness["distance_ulp_diff"])
        self.assertIsNone(nan_witness["nsim_ulp_diff"])
        self.assertFalse(nan_witness["same_path"])

    def test_format_request_rejects_control_chars_and_parse_response_validates(self):
        self.assertEqual(protocol.format_request_line("PING", "r1"), "PING\tr1\n")
        for bad in ("a\tb", "a\nb", "a\rb"):
            with self.assertRaises(protocol.ProtocolError):
                protocol.format_request_line("PING", bad)

        sha = "a" * 64
        ok = protocol.parse_response_line(f"OK\tr7\t3f000000\t3fe0000000000000\t3\t{sha}\t3\n", "r7")
        self.assertEqual(ok.kind, "OK")
        self.assertEqual(ok.path_len, 3)
        with self.assertRaisesRegex(protocol.ProtocolError, "Request ID desync"):
            protocol.parse_response_line(f"OK\tr8\t3f000000\t3fe0000000000000\t3\t{sha}\t3\n", "r7")


class PersistentWorkerLifecycleTests(unittest.TestCase):
    def _mock_cmd(self, mode: str, target: str = "SSE2", stderr_spam: int = 0) -> list[str]:
        return [sys.executable, "-u", "-c", MOCK_WORKER_CODE, mode, target, str(stderr_spam)]

    def test_startup_rejects_non_sse2_worker_process(self):
        with self.assertRaisesRegex(protocol.ProtocolError, "expected 'SSE2', got 'AVX2'"):
            with protocol.PersistentPyohrliWorker(self._mock_cmd("clean", target="AVX2")):
                pass

    def test_eval_verify_distance_and_auto_restart_on_all_faults(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            with protocol.PersistentPyohrliWorker(
                self._mock_cmd("clean"),
                cwd=cwd,
                eval_timeout_s=0.2,
            ) as worker:
                worker.ping()
                r1 = worker.eval_f32_files(cwd / "pairA.f32", cwd / "pairA_e.f32", 1128)
                r2 = worker.eval_f32_files(
                    cwd / "pairA.f32", cwd / "pairA_e.f32", 1128, verify_distance=True
                )
                self.assertEqual(r1.dist_f32_hex, r2.dist_f32_hex)
                self.assertEqual(r1.path_sha256, r2.path_sha256)
                self.assertEqual(worker.restart_count, 0)

                with self.assertRaises(protocol.WorkerEvalError):
                    worker.eval_f32_files(cwd / "trigger-error.f32", cwd / "x.f32", 64)
                self.assertEqual(worker.restart_count, 1)

                with self.assertRaises(protocol.ProtocolError):
                    worker.eval_f32_files(cwd / "trigger-mismatch.f32", cwd / "x.f32", 64)
                self.assertEqual(worker.restart_count, 2)

                with self.assertRaises(protocol.WorkerTimeoutError):
                    worker.eval_f32_files(cwd / "trigger-timeout.f32", cwd / "x.f32", 64)
                self.assertEqual(worker.restart_count, 3)

                with self.assertRaises(protocol.ProtocolError):
                    worker.eval_f32_files(cwd / "trigger-eof.f32", cwd / "x.f32", 64)
                self.assertEqual(worker.restart_count, 4)

                recovered = worker.eval_f32_files(cwd / "pairA.f32", cwd / "pairA_e.f32", 1128)
                self.assertEqual(recovered.dist_f32_hex, r1.dist_f32_hex)

    def test_stderr_cap_rotation_and_order_permutation_leakage_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            with protocol.PersistentPyohrliWorker(
                self._mock_cmd("clean", stderr_spam=512),
                cwd=cwd,
                max_stderr_bytes=800,
            ) as worker:
                worker.eval_f32_files(cwd / "a.f32", cwd / "b.f32", 564)
                self.assertEqual(worker.restart_count, 0)
                worker.eval_f32_files(cwd / "a.f32", cwd / "b.f32", 564)
                self.assertEqual(worker.restart_count, 1)
                self.assertTrue(worker.restart_reasons[-1].startswith("stderr-cap:"))

            pairs = [
                ("p0", cwd / "alpha.f32", cwd / "alpha_e.f32", 564),
                ("p1", cwd / "bravo.f32", cwd / "bravo_e.f32", 1128),
                ("p2", cwd / "charlie.f32", cwd / "charlie_e.f32", 4096),
            ]

            def fresh(mode: str):
                def _run(rp: Path, ep: Path, n: int):
                    with protocol.PersistentPyohrliWorker(self._mock_cmd(mode), cwd=cwd) as one:
                        return one.eval_f32_files(rp, ep, n)
                return _run

            with protocol.PersistentPyohrliWorker(self._mock_cmd("clean"), cwd=cwd) as clean:
                rep = protocol.check_order_permutation_invariance(clean, fresh("clean"), pairs)
                self.assertEqual(rep["forward_exact_matches"], 3)
                self.assertEqual(rep["reverse_exact_matches"], 3)

            with protocol.PersistentPyohrliWorker(self._mock_cmd("leaky"), cwd=cwd) as leaky:
                with self.assertRaises(protocol.StateLeakageError) as ctx:
                    protocol.check_order_permutation_invariance(leaky, fresh("leaky"), pairs)
                self.assertGreater(ctx.exception.witness["abs_diff"], 0.0)


class TieFlipClassifierTests(unittest.TestCase):
    def test_nextafter_f32_steps_by_exact_1ulp_and_clamps_domain(self):
        one_minus = protocol.nextafter_f32(1.0, -1)
        self.assertLess(one_minus, 1.0)
        self.assertEqual(protocol.nextafter_f32(1.0, +1), 1.0)
        self.assertEqual(protocol.nextafter_f32(-1.0, -1), -1.0)
        # Stepping from 0.0 hits binary32 smallest subnormal 2^-149.
        sub_pos = protocol.nextafter_f32(0.0, +1)
        sub_neg = protocol.nextafter_f32(0.0, -1)
        self.assertEqual(protocol.float32_to_hex(sub_pos), "00000001")
        self.assertEqual(protocol.float32_to_hex(sub_neg), "80000001")
        self.assertEqual(len(protocol.perturb_f32_ulp([0.0, 0.5, 1.0], +1)), 3)

    def test_classifier_distinguishes_tolerance_tie_flips_and_real_bugs(self):
        p_a = "1" * 64
        p_b = "2" * 64
        p_c = "3" * 64

        # 1. Within tolerance.
        c = protocol.classify_divergence(
            protocol.EvalSnapshot(0.25, 10, p_a),
            protocol.EvalSnapshot(0.25 + 5e-7, 10, p_a),
            [],
            abs_tol=1e-6,
        )
        self.assertEqual(c.classification, "within_tolerance")

        # 2. Same path with +1e-4 bias -> same_path_divergence (NEVER tie flip).
        c = protocol.classify_divergence(
            protocol.EvalSnapshot(0.25, 10, p_a),
            protocol.EvalSnapshot(0.2501, 10, p_a),
            [],
            abs_tol=1e-6,
        )
        self.assertEqual(c.classification, "same_path_divergence")

        # 3. Non-finite distance -> NEVER tie flip.
        c = protocol.classify_divergence(
            protocol.EvalSnapshot(0.25, 10, p_a),
            protocol.EvalSnapshot(math.nan, 10, p_b),
            [],
            abs_tol=1e-6,
        )
        self.assertEqual(c.classification, "path_divergence")

        # 4. Different paths, C++ flips to Torch's path on +1 ULP and agrees -> dtw_tie_flip.
        probes_tie = [
            protocol.UlpProbeOutcome(
                "ref+1ulp",
                protocol.EvalSnapshot(0.31, 11, p_b),
                protocol.EvalSnapshot(0.31, 11, p_b),
            ),
            protocol.UlpProbeOutcome(
                "ref-1ulp",
                protocol.EvalSnapshot(0.25, 10, p_a),
                protocol.EvalSnapshot(0.25, 10, p_a),
            ),
        ]
        c = protocol.classify_divergence(
            protocol.EvalSnapshot(0.25, 10, p_a),
            protocol.EvalSnapshot(0.31, 11, p_b),
            probes_tie,
            abs_tol=1e-6,
        )
        self.assertEqual(c.classification, "dtw_tie_flip")
        self.assertTrue(c.cpp_path_flipped_on_1ulp)
        self.assertTrue(c.cpp_1ulp_matched_torch_path)
        self.assertTrue(c.torch_1ulp_matched_cpp_path)

        c = protocol.classify_divergence(
            protocol.EvalSnapshot(0.25, 10, p_a),
            protocol.EvalSnapshot(0.251, 11, p_b),
            probes_tie,
        )
        self.assertEqual(c.classification, "dtw_tie_flip")

        # 4c. Only the C++ path flips, to a third path: not a tie flip.
        c = protocol.classify_divergence(
            protocol.EvalSnapshot(0.25, 10, p_a),
            protocol.EvalSnapshot(0.251, 11, p_b),
            [
                protocol.UlpProbeOutcome(
                    "ref+1ulp",
                    protocol.EvalSnapshot(0.27, 12, p_c),
                    protocol.EvalSnapshot(0.251, 11, p_b),
                ),
            ],
        )
        self.assertEqual(c.classification, "unresolved_path_sensitive")
        self.assertFalse(c.torch_path_flipped_on_1ulp)

        # 5. Bias hiding on a tie: paths agree on +1 ULP probe, yet distance still differs by 1e-4.
        probes_biased_tie = [
            protocol.UlpProbeOutcome(
                "ref+1ulp",
                protocol.EvalSnapshot(0.31, 11, p_b),
                protocol.EvalSnapshot(0.3101, 11, p_b),
            ),
        ]
        c = protocol.classify_divergence(
            protocol.EvalSnapshot(0.25, 10, p_a),
            protocol.EvalSnapshot(0.3101, 11, p_b),
            probes_biased_tie,
            abs_tol=1e-6,
        )
        self.assertEqual(c.classification, "same_path_divergence")

        # 6. Genuine path divergence (e.g. off-by-one shift): paths stay locally stable under ±1 ULP.
        probes_stable = [
            protocol.UlpProbeOutcome(
                "ref+1ulp",
                protocol.EvalSnapshot(0.25, 10, p_a),
                protocol.EvalSnapshot(0.42, 12, p_b),
            ),
            protocol.UlpProbeOutcome(
                "ref-1ulp",
                protocol.EvalSnapshot(0.25, 10, p_a),
                protocol.EvalSnapshot(0.42, 12, p_b),
            ),
        ]
        c = protocol.classify_divergence(
            protocol.EvalSnapshot(0.25, 10, p_a),
            protocol.EvalSnapshot(0.42, 12, p_b),
            probes_stable,
            abs_tol=1e-6,
        )
        self.assertEqual(c.classification, "path_divergence")
        self.assertFalse(c.cpp_path_flipped_on_1ulp)
        self.assertFalse(c.torch_path_flipped_on_1ulp)


class PinsAndGuardrailsTests(unittest.TestCase):
    def test_pinned_digests_compiler_flags_and_worker_cc_assertions(self):
        self.assertRegex(
            protocol.BASE_IMAGE,
            r"^docker\.io/library/gcc:14\.2\.0-bookworm@sha256:[0-9a-f]{64}$",
        )
        self.assertEqual(
            protocol.GOOGLE_ZIMTOHRLI_COMMIT, "bca3c9cdaa505b2c1c2c4ef083c514db9f5f1d94"
        )
        self.assertEqual(
            protocol.HIGHWAY_COMMIT, "7fff3c667fb62475cdfb2b6c441452c8223c1a67"
        )
        for sha in (
            protocol.PYTHON_STANDALONE_SHA256,
            protocol.GOOGLE_ZIMTOHRLI_SHA256,
            protocol.HIGHWAY_SHA256,
        ):
            self.assertRegex(sha, r"^[0-9a-f]{64}$")

        for flag in ("-O3", "-march=x86-64", "-ffp-contract=off", "-DHWY_COMPILE_ONLY_STATIC"):
            self.assertIn(flag, protocol.PYOHRLI_CXXFLAGS)

        worker_src = (HARNESS / "worker.cc").read_text(encoding="utf-8")
        for required in (
            "static_assert(HWY_TARGETS == HWY_SSE2",
            "static_assert(HWY_STATIC_TARGET == HWY_SSE2",
            "hwy::TargetName(HWY_STATIC_TARGET)",
            "setrlimit(RLIMIT_AS",
            "VERIFY_DISTANCE",
        ):
            self.assertIn(required, worker_src)

    def test_modal_launcher_defaults_to_dry_run_and_pins_packages(self):
        self.assertNotIn(str(HARNESS), sys.path)
        args = modal_fuzz.parse_args([])
        self.assertFalse(args.run)
        self.assertEqual(args.cpu, 16)
        self.assertEqual(args.gpu, "L4")
        self.assertEqual(args.short_examples, 2000)
        self.assertEqual(args.long_examples, 100)
        for pkg in ("torch==2.14.1+cu130", "hypothesis==6.170.27", "numpy==2.5.5"):
            self.assertIn(pkg, modal_fuzz.PIP_PACKAGES)
        lock = (HARNESS / "requirements.lock").read_text(encoding="utf-8")
        entries = re.findall(r"(?m)^(\S+==\S+) \\\n((?:    --hash=sha256:[0-9a-f]{64}.*\n)+)", lock)
        locked = {spec.lower() for spec, _ in entries}
        self.assertEqual(len(entries), len(re.findall(r"(?m)^[^#\s]", lock)))  # Every entry has a hash.
        self.assertLessEqual({spec.lower() for spec in modal_fuzz.PIP_PACKAGES}, locked)
        self.assertIn("--require-hashes", modal_fuzz.build_pip_install_command())
        self.assertNotIn("-e .", modal_fuzz.build_wheel_install_command())
        cmd = protocol.build_worker_command(Path("/opt/pyohrli_fuzz/pyohrli_worker"))
        self.assertEqual(cmd, ["/opt/pyohrli_fuzz/pyohrli_worker", "--rlimit-as-mb", "4096"])

    def test_modal_launcher_rejects_resources_outside_the_caps(self):
        for name, cap in (("cpu", 16), ("memory", 32768), ("timeout", 3600)):
            for bad in (cap + 1, 0, -1):
                with self.subTest(name=name, bad=bad), self.assertRaisesRegex(ValueError, f"{name} must be between"):
                    modal_fuzz.validate_cli_args(modal_fuzz.parse_args([f"--{name}", str(bad)]))
            args = modal_fuzz.parse_args([f"--{name}", str(cap)])
            with mock.patch.object(modal_fuzz, "_has_valid_git_metadata", return_value=False), \
                    self.assertRaisesRegex(ValueError, "lacks valid git metadata"):  # The next check.
                modal_fuzz.validate_cli_args(args)
        self.assertEqual(modal_fuzz.parse_args(["--gpu", "none"]).gpu, "none")
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            modal_fuzz.parse_args(["--gpu", "H100:8"])

    def test_all_hypothesis_settings_use_quiet_verbosity_and_no_database(self):
        driver_src = (HARNESS / "fuzz_driver.py").read_text(encoding="utf-8")
        self.assertNotIn("real_divergences", driver_src)
        self.assertNotIn("real_div=", driver_src)

        tree = ast.parse(driver_src, filename="fuzz_driver.py")
        settings_calls: list[tuple[str, dict[str, ast.AST]]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                for dec in node.decorator_list:
                    if (
                        isinstance(dec, ast.Call)
                        and isinstance(dec.func, ast.Name)
                        and dec.func.id == "settings"
                    ):
                        kw = {k.arg: k.value for k in dec.keywords if k.arg is not None}
                        settings_calls.append((node.name, kw))

        self.assertEqual(
            sorted(name for name, _ in settings_calls),
            ["check_planted_bias", "check_planted_fmad", "check_planted_shift", "run_one"],
        )
        for fn_name, kw in settings_calls:
            with self.subTest(fn=fn_name):
                self.assertIn("database", kw)
                self.assertIsInstance(kw["database"], ast.Constant)
                self.assertIsNone(kw["database"].value)

                self.assertIn("verbosity", kw)
                val = kw["verbosity"]
                self.assertIsInstance(val, ast.Attribute)
                self.assertIsInstance(val.value, ast.Name)
                self.assertEqual(val.value.id, "Verbosity")
                self.assertEqual(val.attr, "quiet")

                self.assertIn("print_blob", kw)
                self.assertIsInstance(kw["print_blob"], ast.Constant)
                self.assertIs(kw["print_blob"].value, False)


if __name__ == "__main__":
    unittest.main()
