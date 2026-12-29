"""Two-report controls with an independent cross-check of the NumPy recipe."""

import hashlib
import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmarks import compare_timings as timing
from benchmarks import measure


def reports():
    common = dict(
        schema=1,
        status="MEASURED",
        repeated_distances="EXACT",
        speedup="BLOCKED",
        numerical_parity="UNMEASURED",
        scope="host",
        timer="time.perf_counter",
        harness_sha256=timing.HARNESS,
        recipe="zim-bench-v1",
        case="latency",
        sample_rate=48_000,
        dtype="<f4",
        shape=[2, 2, 512],
        pair_sha256_order=["reference", "estimate"],
        pair_sha256=[
            [
                "3477721f5ca84990ad539e41f7d403c919667c1812d9846c0fa6fc0dabc6235d",
                "cb0138d349d06589701dea1e40c298911dd78d374ae50ae16a673754968868b1",
            ],
            [
                "b48958eaa4b0b68f1b914af4e94d63bc3d46d7ed37e07ad3692575526bc16b5d",
                "43a2f89019447ad23a6694bd76aeb5905ea9f865e9bac9964339147cd118e619",
            ],
        ],
        warmup=1,
        repeats=2,
        staging_seconds=0.1,
        setup_seconds=1.0,
        first_call_seconds=8.0,
        channel_distances=[[0.0, 0.25], [0.75, 1.0]],
    )
    google = dict(
        common,
        profile="google",
        device="cpu",
        mode="portable",
        workers=2,
        sha256="a" * 64,
        wrapper_sha256=timing.WRAPPER,
        output_dtype="<f8",
        synchronization="synchronous CPU return",
        seconds=[2.0, 6.0],
        median_seconds=4.0,
        p95_seconds=6.0,
        audio_seconds_per_second=1024 / 48000 / 4,
    )
    functional = dict(
        deepcopy(common),
        profile="functional",
        device="cuda",
        mode="cuda",
        backend="auto",
        resolved_backend="torch",
        workers=1,
        call_shape=[2, 2, 512],
        output_dtype="<f4",
        scorer_sha256="b" * 64,
        torch_build_sha256="c" * 64,
        api="torchzimtohrli.functional.zimtohrli",
        operand_order=["estimate", "reference"],
        inference_mode=True,
        ambient_autocast=False,
        synchronization="torch.cuda.synchronize before and after each call",
        seconds=[3.0, 1.0],
        median_seconds=2.0,
        p95_seconds=3.0,
        audio_seconds_per_second=1024 / 48000 / 2,
    )
    return google, functional


class CompareTimings(unittest.TestCase):
    def test_previous_reports_replay_but_versions_cannot_mix(self):
        for previous in (
            "ae3ab4acc7eb61809061b7d4f26480455af39dcc25bdea0276b06cea8aa6a404",
            "cd14f90454d55f84526ab4c70ef9e27982f33e4de8d113221456accc28068c0a",
        ):
            google, functional = reports()
            google["harness_sha256"] = previous
            with self.assertRaisesRegex(ValueError, "harness_sha256"):
                timing.compare(google, functional)
            functional["harness_sha256"] = previous
            with self.assertRaisesRegex(ValueError, "backend metadata"):
                timing.compare(google, functional)
            del functional["backend"], functional["resolved_backend"]
            result = timing.compare(google, functional)
            self.assertEqual(result["harness_sha256"], previous)
            self.assertEqual(result["backend"], "UNRECORDED")
            self.assertEqual(result["resolved_backend"], "UNRECORDED")
        # Runs from before we recorded the CPU loops still name their backend.
        google, functional = reports()
        google["harness_sha256"] = functional["harness_sha256"] = timing.BEFORE_LOOPS
        self.assertEqual(timing.compare(google, functional)["resolved_backend"], "torch")

    def test_google_report_rejects_torch_only_fields(self):
        # Every name measure.py writes in a Torch run and never in a Google run.
        names = """
            ambient_autocast api autocast_dtype backend baseline_allocated_bytes
            baseline_reserved_bytes call_shape cpu_loops cuda cuda_matmul_fp32_precision
            cuda_runtime_version cudnn_benchmark cudnn_deterministic cudnn_fp32_precision
            cudnn_version default_dtype deterministic_algorithms deterministic_warn_only
            fp32_precision gpu gpu_capability gpu_free_after_bytes gpu_total_bytes
            inference_mode interop intraop nvidia_driver operand_order peak_allocated_bytes
            peak_reserved_bytes resolved_backend scorer_sha256 torch torch_build_sha256
            torch_cuda_build torch_git_version torchzimtohrli
        """.split()
        for key in names:
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "Google report fields"):
                google, functional = reports()
                google[key] = functional.get(key, "planted")
                timing.compare(google, functional)

    def test_accepts_every_field_of_a_google_run(self):
        args = "google --batch 2 --channels 2 --warmup 1 --repeats 2".split()
        _, functional = reports()
        output = io.StringIO()
        # Stand in for the native extension. The harness writes the report itself.
        pins = Path("_pyohrli.so"), "a" * 64
        with (
            patch.object(measure, "native_pins", return_value=pins),
            patch.object(measure, "load_native"),
            patch.object(measure, "native_pair", return_value=[0.0, 0.25]),
            redirect_stdout(output),
        ):
            self.assertEqual(measure.main(args), 0)
        result = timing.compare(json.loads(output.getvalue()), functional)
        self.assertEqual(result["status"], "DESCRIPTIVE")

    def test_only_a_supported_long_call_can_report_automatic_fusion(self):
        google, functional = reports()
        self.assertEqual(timing.compare(google, functional)["resolved_backend"], "torch")
        del functional["resolved_backend"]
        with self.assertRaisesRegex(ValueError, "resolved_backend"):
            timing.compare(google, functional)
        functional["resolved_backend"] = "cuda_fused"
        with self.assertRaisesRegex(ValueError, "resolved_backend"):
            timing.compare(google, functional)
        # Check the long-call metadata without generating eight seconds of PCM.
        functional.update(
            case="checkpoint",
            shape=[2, 2, 384_000],
            call_shape=[2, 2, 384_000],
            audio_seconds_per_second=8.0,
        )
        timing._validate(functional, google=False)

    def test_batch_16_pcm_matches_the_harness_and_requires_its_revision(self):
        self.assertEqual(timing.BATCHES_BY_HARNESS[timing.HARNESS], measure.BATCHES)
        shape = [16, 2, 512]
        reference, estimate, hashes = measure.inputs(*shape)
        actual = [
            [hashlib.sha256(pcm.tobytes()).hexdigest() for pcm in pair]
            for pair in zip(reference, estimate, strict=True)
        ]
        self.assertEqual(hashes, actual)
        self.assertEqual(list(timing._hashes(*shape)), actual)
        pair = reports()
        for row in pair:
            row.update(shape=shape, pair_sha256=actual)
            row["channel_distances"] *= 8
            row["audio_seconds_per_second"] *= 8
        pair[1]["call_shape"] = shape
        expected = timing.compare(*pair)
        self.assertEqual(expected["channel_count"], 32)
        for row in pair:
            row["harness_sha256"] = timing.PREVIOUS_HARNESS
        with self.assertRaisesRegex(ValueError, "batch"):
            timing.compare(*pair)
        for row in pair:
            row["harness_sha256"] = timing.HARNESS
        self.assertEqual(timing.compare(*pair), expected)

    def test_mono_rank_and_hash_vector_from_the_measurement_harness(self):
        google, functional = reports()
        for row in (google, functional):
            del row["mode"]
            row.update(
                workers=1,
                shape=[1, 1, 512],
                repeats=20,
                warmup=0,
                seconds=[float(n) for n in range(20, 0, -1)],
                p95_seconds=19.0,
                median_seconds=10.5,
                audio_seconds_per_second=512 / 48000 / 10.5,
                channel_distances=[[0.25]],
                pair_sha256=[
                    [
                        "9c7263c1081c48ace758dc08c74832d19957de1b547a070508665d4ee8597d6f",
                        "24552782a8a8328867ee2e1957bb5f5683c387cfc0ddca8a45d70d8d5dc30326",
                    ]
                ],
            )
        functional["call_shape"] = [1, 512]
        self.assertEqual(timing.compare(google, functional)["channel_count"], 1)
        functional["p95_seconds"] = 20.0
        with self.assertRaisesRegex(ValueError, "p95"):
            timing.compare(google, functional)

    def test_descriptive_only_even_on_exact_agreement(self):
        google, functional = reports()
        harness = Path(timing.__file__).with_name("measure.py").read_bytes()
        self.assertEqual(hashlib.sha256(harness).hexdigest(), timing.HARNESS)
        result = timing.compare(google, functional)
        self.assertEqual(result["status"], "DESCRIPTIVE")
        self.assertEqual(result["numerical_parity"], "UNMEASURED")
        self.assertEqual(result["speedup"], "BLOCKED")
        self.assertEqual(result["channel_count"], 4)
        self.assertEqual(result["unequal_channels"], 0)
        self.assertEqual(result["google_over_functional_median_seconds"], 2.0)
        # Swapping two lanes leaves their mean unchanged.
        functional["channel_distances"][1].reverse()
        changed = timing.compare(google, functional)
        self.assertEqual(changed["unequal_channels"], 2)
        self.assertEqual(changed["max_abs_difference"], 0.25)
        self.assertEqual(changed["mean_abs_difference"], 0.125)
        functional["channel_distances"][1].reverse()
        self.assertEqual(timing.compare(google, functional), result)

    def test_reject_corruption_in_either_record(self):
        for side, mutations in enumerate(
            (
                (
                    ("profile", "challenge", "profile"),
                    ("workers", 3, "counts"),
                    ("schema", True, "schema"),
                    ("status", "BLOCKED", "status"),
                    ("harness_sha256", "f" * 64, "harness_sha256"),
                    ("sha256", timing.CHALLENGE, "Google extension"),
                    ("wrapper_sha256", "a" * 64, "wrapper_sha256"),
                    ("shape", [True, 2, 512], "shape"),
                    ("warmup", 0, "warmup"),
                    ("sample_rate", 44_100, "sample_rate"),
                    ("dtype", "<f8", "dtype"),
                    ("seconds", [0.0, 8.0], "seconds"),
                    ("p95_seconds", 4.0, "p95"),
                    ("channel_distances", [[0.0, 0.25]], "distance batch"),
                    ("pair_sha256_order", ["estimate", "reference"], "pair_sha256_order"),
                ),
                (
                    ("device", "cpu", "device"),
                    ("mode", "portable", "functional mode"),
                    ("backend", "torch", "backend"),
                    ("resolved_backend", "unknown", "resolved_backend"),
                    ("scope", "resident", "scope"),
                    ("workers", True, "workers"),
                    ("case", "checkpoint", "case length"),
                    ("call_shape", [2, 512], "call_shape"),
                    ("operand_order", ["reference", "estimate"], "operand_order"),
                    ("scorer_sha256", "A" * 64, "scorer_sha256"),
                    ("synchronization", "unsynchronized", "synchronization"),
                    ("repeated_distances", "CHANGED", "repeated_distances"),
                    ("repeats", 3, "seconds"),
                    ("median_seconds", 1.0, "median"),
                    ("audio_seconds_per_second", 1.0, "throughput"),
                    ("first_call_seconds", float("inf"), "first_call_seconds"),
                    ("channel_distances", [[0.0, True], [0.75, 1.0]], "distance"),
                    ("pair_sha256", [], "pair_sha256"),
                ),
            )
        ):
            for key, value, rejected in mutations:
                with (
                    self.subTest(side=side, field=key),
                    self.assertRaisesRegex(ValueError, f"unmatched {rejected}$"),
                ):
                    pair = reports()
                    pair[side][key] = value
                    timing.compare(*pair)

    def test_matching_wrong_hashes_are_not_enough(self):
        pair = reports()
        for row in pair:
            row["pair_sha256"].reverse()
        with self.assertRaisesRegex(ValueError, "PCM"):
            timing.compare(*pair)

    def test_cli_does_not_echo_private_reports_or_paths(self):
        with TemporaryDirectory() as folder:
            paths = [Path(folder) / name for name in ("private-a", "private-b")]

            def run():
                return subprocess.run(
                    [sys.executable, "-I", timing.__file__, *paths],
                    text=True,
                    capture_output=True,
                )

            for path, row in zip(paths, reports(), strict=True):
                row["processor"] = "private-metadata"
                path.write_text(json.dumps(row))
            baseline = run()
            self.assertEqual(baseline.returncode, 0)
            self.assertEqual(json.loads(baseline.stdout), timing.compare(*reports()))
            self.assertNotIn("private", baseline.stdout + baseline.stderr)
            original = paths[0].read_text()
            for extra in ('"schema":1', '"ignored":NaN', '"ignored":1e9999'):
                paths[0].write_text("{" + extra + "," + original[1:])
                invalid = run()
                self.assertEqual((invalid.returncode, invalid.stdout), (2, ""))
                self.assertNotIn("private", invalid.stderr)
            paths[0].write_text(original)
            self.assertEqual(run().stdout, baseline.stdout)
