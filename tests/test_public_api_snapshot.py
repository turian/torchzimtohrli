"""Check the public API, signatures, and runnable recipes."""

from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
from importlib import metadata
import importlib.util
import inspect
from io import StringIO
import math
import os
from pathlib import Path
import re
import runpy
import statistics
import subprocess
import sys
import unittest
from unittest import mock

import torch
import torch.distributed as dist
import torchzimtohrli as tz

HAS_TORCHMETRICS = importlib.util.find_spec("torchmetrics") is not None
REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_ALL = [
    "Zimtohrli",
    "ZimtohrliDetails",
    "zimtohrli",
    "zimtohrli_details",
    "zimtohrli_to_mos",
]
EXPECTED_DIR = sorted([*EXPECTED_ALL, "__version__"])

REMOVED_LEGACY_ATTRS = (
    "distance",
    "distance_batch",
)


def _sig_spec(callable_obj) -> list[tuple[str, inspect._ParameterKind, object]]:
    return [
        (param.name, param.kind, param.default)
        for param in inspect.signature(callable_obj).parameters.values()
    ]


class PublicApiSnapshot(unittest.TestCase):
    def test_exact_all_dir_and_version(self):
        self.assertEqual(sorted(tz.__all__), EXPECTED_ALL)
        self.assertNotIn("__version__", tz.__all__)
        self.assertEqual(dir(tz), EXPECTED_DIR)
        self.assertIsInstance(tz.__version__, str)
        self.assertTrue(tz.__version__)
        try:
            installed_version = metadata.version("torchzimtohrli")
        except metadata.PackageNotFoundError:
            self.assertEqual(tz.__version__, "0+unknown")
        else:
            self.assertEqual(tz.__version__, installed_version)

    def test_removed_legacy_exports_absent_from_top_level(self):
        for name in REMOVED_LEGACY_ATTRS:
            with self.subTest(removed=name):
                self.assertNotIn(name, tz.__all__)
                self.assertNotIn(name, dir(tz))
                self.assertFalse(hasattr(tz, name))
                with self.assertRaises(AttributeError):
                    getattr(tz, name)

    def test_exact_public_signatures(self):
        empty = inspect.Parameter.empty
        pos_or_kw = inspect.Parameter.POSITIONAL_OR_KEYWORD
        kw_only = inspect.Parameter.KEYWORD_ONLY
        var_kw = inspect.Parameter.VAR_KEYWORD

        self.assertEqual(
            _sig_spec(tz.zimtohrli),
            [
                ("preds", pos_or_kw, empty),
                ("target", pos_or_kw, empty),
                ("fs", pos_or_kw, 48_000),
                ("channel_dim", kw_only, None),
                ("channel_reduction", kw_only, "mean"),
                ("backend", kw_only, "auto"),
            ],
        )
        self.assertEqual(
            _sig_spec(tz.zimtohrli_details),
            [
                ("reference", kw_only, empty),
                ("degraded", kw_only, empty),
                ("fs", kw_only, 48_000),
                ("channel_dim", kw_only, None),
                ("channel_reduction", kw_only, "mean"),
                ("backend", kw_only, "auto"),
                ("return_alignment", kw_only, False),
            ],
        )
        self.assertEqual(
            tz.ZimtohrliDetails._fields,
            ("distance", "mos", "channel_distances", "sample_rate"),
        )
        self.assertEqual(
            _sig_spec(tz.ZimtohrliDetails),
            [(name, pos_or_kw, empty) for name in tz.ZimtohrliDetails._fields],
        )
        self.assertEqual(
            _sig_spec(tz.zimtohrli_to_mos),
            [("distance", pos_or_kw, empty)],
        )

        if HAS_TORCHMETRICS:
            cls = tz.Zimtohrli
            self.assertIs(cls.higher_is_better, False)
            self.assertIs(cls.is_differentiable, True)
            self.assertIs(cls.full_state_update, False)
            self.assertEqual(
                _sig_spec(cls.__init__),
                [
                    ("self", pos_or_kw, empty),
                    ("fs", pos_or_kw, 48_000),
                    ("channel_dim", kw_only, None),
                    ("channel_reduction", kw_only, "mean"),
                    ("backend", kw_only, "auto"),
                    ("kwargs", var_kw, empty),
                ],
            )
            self.assertEqual(
                _sig_spec(cls.forward),
                [
                    ("self", pos_or_kw, empty),
                    ("preds", pos_or_kw, empty),
                    ("target", pos_or_kw, empty),
                ],
            )
            self.assertEqual(
                _sig_spec(cls.update),
                [
                    ("self", pos_or_kw, empty),
                    ("preds", pos_or_kw, empty),
                    ("target", pos_or_kw, empty),
                ],
            )
            self.assertEqual(
                _sig_spec(cls.compute),
                [("self", pos_or_kw, empty)],
            )

    def test_details_rejects_positional_arguments(self):
        x = torch.zeros(64, dtype=torch.float32)
        with self.assertRaises(TypeError):
            tz.zimtohrli_details(x, x)  # type: ignore[misc]
        with self.assertRaises(TypeError):
            tz.zimtohrli_details(x, degraded=x)  # type: ignore[misc]

    @torch.no_grad()
    def test_quiet_band_additions(self):
        # Google bca3c9cd, static SSE2, GCC 14.2, contraction off. Synthesize
        # once on CPU so both backends see exactly the same float32 samples.
        # Native scores and build record: https://github.com/turian/torchzimtohrli/issues/404
        # The verifier regenerates the six waves in this order and requires the
        # same SHA-256 of their concatenated little-endian float32 bytes (quiet
        # then loud). No sine here lies within 70,000 float64 ulps of a float32
        # rounding boundary, so libraries that differ in the last bit agree.
        t = torch.arange(48_000, dtype=torch.float64) / 48_000
        cases = []
        for hz, change in ((1000, 0.013409435749053955), (15000, 0.028046607971191406),
                           (23000, 0.01617377996444702)):
            tone = torch.sin(2 * math.pi * hz * t).float()
            quiet = 1e-6 * tone
            cases.append((hz, change, quiet, quiet + 0.5 * tone))
        digest = hashlib.sha256()
        for _, _, quiet, loud in cases:
            for wave in (quiet, loud):
                digest.update(bytes(wave.view(torch.uint8).tolist()))
        self.assertEqual(digest.hexdigest(),
                         "cf2a3c21dd4761305d9ba3b532a318a62046dd083a266b1308fc54b749e289b2")
        for hz, change, quiet, loud in cases:
            for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
                with self.subTest(hz=hz, device=device):
                    ref = torch.stack([quiet, quiet, loud, loud]).to(device)
                    deg = torch.stack([quiet, loud, quiet, loud]).to(device)
                    singles = torch.stack([
                        tz.zimtohrli_details(reference=r, degraded=d, fs=48_000).distance
                        for r, d in zip(ref, deg, strict=True)
                    ])
                    self.assertEqual(singles[[0, 3]].tolist(), [0., 0.])
                    torch.testing.assert_close(singles[[1, 2]], singles.new_full((2,), change),
                                               rtol=0, atol=2**-24)
                    order = [2, 0, 3, 1]
                    batch = tz.zimtohrli_details(reference=ref[order], degraded=deg[order], fs=48_000)
                    torch.testing.assert_close(batch.distance, singles[order], rtol=0, atol=0)
                    torch.testing.assert_close(batch.channel_distances, singles[order, None],
                                               rtol=0, atol=0)

    def test_preds_target_parity_and_argument_order_asymmetry(self):
        # Asymmetric directional-tie witness from tests/test_batch.py ("first").
        wave = torch.zeros(2, 2820, dtype=torch.float32)
        a, b = wave
        a[564] = b[1128] = 2**-21
        a[2202] = 0.5
        b.view(torch.int32)[2512] = 0x3F2C1860

        d_ba = tz.zimtohrli(b, a, fs=48_000)
        d_ab = tz.zimtohrli(a, b, fs=48_000)
        self.assertGreater(abs(d_ba.item() - d_ab.item()), 1e-4)

        det_ba = tz.zimtohrli_details(reference=a, degraded=b, fs=48_000)
        det_ab = tz.zimtohrli_details(reference=b, degraded=a, fs=48_000)
        self.assertIsInstance(det_ba, tz.ZimtohrliDetails)
        self.assertEqual(det_ba.sample_rate, 48_000)
        self.assertEqual(det_ba.distance.shape, ())
        self.assertEqual(det_ba.mos.shape, ())
        self.assertEqual(det_ba.channel_distances.shape, (1,))
        torch.testing.assert_close(det_ba.distance, d_ba, rtol=0, atol=0)
        torch.testing.assert_close(det_ab.distance, d_ab, rtol=0, atol=0)
        torch.testing.assert_close(det_ba.channel_distances[0], d_ba, rtol=0, atol=0)
        torch.testing.assert_close(det_ba.mos, tz.zimtohrli_to_mos(d_ba), rtol=0, atol=0)
        self.assertGreater(det_ba.mos.item(), det_ab.mos.item())

    def test_stereo_channel_dim_reductions_autograd_and_vmap_rejection(self):
        t = torch.arange(192, dtype=torch.float32) / 48_000
        ch0 = 0.4 * torch.sin(2.0 * torch.pi * 440.0 * t)
        ch1 = 0.3 * torch.sin(2.0 * torch.pi * 660.0 * t)
        ref = torch.stack((ch0, ch1))
        deg = torch.stack((ch0, ch1.roll(19) * 0.5))
        ref_batch = torch.stack((ref, ref))
        deg_batch = torch.stack((deg, deg.flip(0)))

        # channel_dim=None preserves [B, 2]; channel_dim=-2 pools to [B].
        per_channel = tz.zimtohrli(deg_batch, ref_batch, fs=48_000)
        self.assertEqual(per_channel.shape, (2, 2))
        pooled_mean = tz.zimtohrli(deg_batch, ref_batch, fs=48_000, channel_dim=-2)
        pooled_rms = tz.zimtohrli(
            deg_batch, ref_batch, fs=48_000, channel_dim=-2, channel_reduction="rms"
        )
        self.assertEqual(pooled_mean.shape, (2,))
        self.assertEqual(pooled_rms.shape, (2,))
        torch.testing.assert_close(pooled_mean, per_channel.mean(dim=-1), rtol=0, atol=0)
        torch.testing.assert_close(
            pooled_rms, per_channel.square().mean(dim=-1).sqrt(), rtol=1e-6, atol=1e-7
        )

        # Single stereo pair with channel_dim=0 or channel_dim=-2 returns scalar distance + [2] channels.
        deg_grad = deg.clone().requires_grad_()
        det = tz.zimtohrli_details(
            reference=ref, degraded=deg_grad, fs=48_000, channel_dim=-2, channel_reduction="rms"
        )
        self.assertEqual(det.distance.shape, ())
        self.assertEqual(det.mos.shape, ())
        self.assertEqual(det.channel_distances.shape, (2,))
        torch.testing.assert_close(det.distance, pooled_rms[0], rtol=0, atol=0)
        torch.testing.assert_close(det.channel_distances, per_channel[0], rtol=0, atol=0)
        det.distance.backward()
        self.assertIsNotNone(deg_grad.grad)
        self.assertTrue(torch.isfinite(deg_grad.grad).all())
        self.assertGreater(deg_grad.grad.abs().max().item(), 0.0)

        # torch.func transforms (grad, jacrev, jvp) work cleanly on zimtohrli_details.
        grad_det = torch.func.grad(
            lambda d: tz.zimtohrli_details(
                reference=ref, degraded=d, fs=48_000, channel_dim=-2, channel_reduction="rms"
            ).distance
        )(deg)
        torch.testing.assert_close(grad_det, deg_grad.grad, rtol=1e-5, atol=1e-6)
        jac_mos = torch.func.jacrev(
            lambda d: tz.zimtohrli_details(
                reference=ref, degraded=d, fs=48_000, channel_dim=-2
            ).mos
        )(deg)
        self.assertEqual(jac_mos.shape, deg.shape)
        self.assertTrue(torch.isfinite(jac_mos).all())
        tangent = torch.ones_like(deg)
        primal_mos, jvp_mos = torch.func.jvp(
            lambda d: tz.zimtohrli_details(
                reference=ref, degraded=d, fs=48_000, channel_dim=-2
            ).mos,
            (deg,),
            (tangent,),
        )
        self.assertTrue(torch.isfinite(primal_mos).all() and torch.isfinite(jvp_mos).all())
        torch.testing.assert_close(jvp_mos, (jac_mos * tangent).sum(), rtol=1e-4, atol=1e-5)

        # Metric with channel_dim=-2 matches functional pooled mean and counts stereo examples.
        if HAS_TORCHMETRICS:
            metric = tz.Zimtohrli(fs=48_000, channel_dim=-2, channel_reduction="rms")
            metric.update(deg_batch, ref_batch)
            self.assertEqual(metric.total.item(), 2)
            torch.testing.assert_close(metric.compute(), pooled_rms.mean())

        # vmap rejection on zimtohrli_details.
        with self.assertRaisesRegex(ValueError, r"vmap.*zimtohrli_details"):
            torch.func.vmap(
                lambda d: tz.zimtohrli_details(reference=ch0, degraded=d).distance
            )(torch.stack((ch0, ch1)))

        # Invalid channel_dim / channel_reduction / fs rejected eagerly.
        with self.assertRaisesRegex(ValueError, "48000"):
            tz.zimtohrli_details(reference=None, degraded=None, fs=44_100)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "channel_reduction"):
            tz.zimtohrli_details(reference=None, degraded=None, channel_reduction="l2")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "channel_dim"):
            tz.zimtohrli(deg, ref, channel_dim=-1)
        with self.assertRaisesRegex(ValueError, "channel_dim"):
            tz.zimtohrli(ch0, ch0, channel_dim=0)

    def test_zimtohrli_to_mos_curve_gradients_and_validation(self):
        # Exact reference formula from pinned google/zimtohrli cpp/zimt/mos.h (bca3c9cd).
        b, c = -6.799e-9, 64.87

        def ref_mos(d: float) -> float:
            exp_neg = math.exp(-c * d)
            return 1.0 + 4.0 * ((1.0 + b) * exp_neg) / (1.0 + b * exp_neg)

        self.assertEqual(tz.zimtohrli_to_mos(0.0), 5.0)
        self.assertEqual(tz.zimtohrli_to_mos(-0.0), 5.0)
        self.assertEqual(tz.zimtohrli_to_mos(0), 5.0)
        self.assertAlmostEqual(tz.zimtohrli_to_mos(1), ref_mos(1.0), places=12)
        for d in (0.0, 0.005, 0.01, 0.05, 0.1, 1.0, 100.0):
            self.assertAlmostEqual(tz.zimtohrli_to_mos(d), ref_mos(d), places=12)

        xs = torch.tensor([0.0, 0.005, 0.01, 0.05, 0.1, 1.0, 100.0], dtype=torch.float32, requires_grad=True)
        ys = tz.zimtohrli_to_mos(xs)
        self.assertEqual(ys.dtype, torch.float32)
        self.assertEqual(ys.shape, xs.shape)
        self.assertEqual(ys[0].item(), 5.0)
        self.assertEqual(ys[-1].item(), 1.0)
        self.assertTrue((ys[:-1] >= ys[1:]).all())
        ys.sum().backward()
        self.assertIsNotNone(xs.grad)
        self.assertTrue(torch.isfinite(xs.grad).all())
        self.assertLess(xs.grad[2].item(), 0.0)
        self.assertEqual(xs.grad[-1].item(), 0.0)

        for bad_val in (-1e-6, float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                tz.zimtohrli_to_mos(bad_val)
            with self.assertRaises(ValueError):
                tz.zimtohrli_to_mos(torch.tensor([0.0, bad_val], dtype=torch.float32))
        for huge_int in (10**400, -(10**400)):
            with self.assertRaises(ValueError):
                tz.zimtohrli_to_mos(huge_int)
        for bad_type in (True, "0.1", None, torch.tensor([0, 1], dtype=torch.int64)):
            with self.assertRaises(TypeError):
                tz.zimtohrli_to_mos(bad_type)  # type: ignore[arg-type]

    def test_warm_import_stays_fast_and_avoids_dynamo_and_torchmetrics(self):
        script = r"""
import gc, sys, time, torch
assert "torch._dynamo" not in sys.modules
# A collection of PyTorch's own objects can fall inside our import. We leave them out and
# still count what the collector spends on ours.
gc.collect()
gc.freeze()
t0 = time.perf_counter()
import torchzimtohrli
elapsed_ms = (time.perf_counter() - t0) * 1000.0
assert "torch._dynamo" not in sys.modules
assert "torchmetrics" not in sys.modules
assert sorted(torchzimtohrli.__all__) == [
    "Zimtohrli",
    "ZimtohrliDetails",
    "zimtohrli",
    "zimtohrli_details",
    "zimtohrli_to_mos",
]
assert "__version__" not in torchzimtohrli.__all__
assert dir(torchzimtohrli) == sorted([*torchzimtohrli.__all__, "__version__"])
assert not hasattr(torchzimtohrli, "distance")
assert not hasattr(torchzimtohrli, "distance_batch")
print(f"{elapsed_ms:.6f}")
"""
        samples_ms: list[float] = []
        for _ in range(3):
            proc = subprocess.run(
                [sys.executable, "-I", "-c", script],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
            samples_ms.append(float(proc.stdout.strip()))
        median_ms = statistics.median(samples_ms)
        self.assertLess(
            median_ms,
            150.0,
            f"median warm import took {median_ms:.1f} ms across runs {samples_ms} (limit 150 ms)",
        )


def _python_examples(name, *, heading=None):
    markdown = (REPO_ROOT / name).read_text(encoding="utf-8")
    if heading is not None:
        markdown = markdown.split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]
    blocks = re.findall(r"^```python\n(.*?)\n```$", markdown, re.MULTILINE | re.DOTALL)
    return [compile(block, name, "exec") for block in blocks]


class RunnableExamplesSmoke(unittest.TestCase):
    @torch.no_grad()
    def test_window_support_example(self):
        # Pinned Google bca3c9cd on the same float32 chirp and its reversal.
        example, = _python_examples(
            "docs/alignment.md", heading="Does every time window have an aligned step?"
        )
        ns = {}
        with redirect_stdout(StringIO()):
            exec(example, ns)
        self.assertEqual(ns["missing"].nonzero().tolist(), [[1, 0, 15]])
        self.assertEqual(ns["later"].step_counts[:, 0, -1].tolist(), [6, 7, 7])
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            with self.subTest(device=device):
                order = [2, 0, 1]
                ref, deg = (ns[k][order].to(device) for k in ("ref", "deg"))
                details, trace = tz.zimtohrli_details(
                    reference=ref, degraded=deg, return_alignment=True
                )
                self.assertEqual(trace.lengths[:, 0].tolist(), [92, 86, 92])
                self.assertEqual(trace.last_frames[:, 0].tolist(), [[85, 78], [85, 85], [78, 85]])
                self.assertEqual((trace.sample_count, trace.hop_samples), (48000, 564))
                self.assertTrue((trace.paths[~trace.valid_steps] == -1).all())
                self.assertTrue(torch.equal(trace.step_similarity.isnan(), ~trace.valid_steps))
                tail = [[73, 80], [74, 81], [75, 82], [76, 83], [77, 84], [78, 84], [78, 85]]
                self.assertEqual(trace.paths[2, 0, 85:92].tolist(), tail)
                self.assertEqual(trace.paths[0, 0, 85:92].flip(-1).tolist(), tail)
                for axis, expected_counts in (
                    ("reference", [7, 6, 0]), ("degraded", [0, 6, 7]), ("later", [7, 6, 7])
                ):
                    w = trace.windows(16, clock=axis)
                    self.assertEqual(w.step_counts[:, 0, -1].tolist(), expected_counts)
                    self.assertTrue(torch.equal(w.step_counts.sum(-1), trace.lengths))
                    self.assertTrue(torch.equal(w.mean_similarity.isnan(), ~w.has_steps))
                    self.assertTrue((w.total_frames.sum(-1) == 86).all())
                    self.assertTrue((w.visited_frames <= w.total_frames).all())
                    means = (w.mean_similarity.nan_to_num() * w.step_counts).sum(-1) / trace.lengths
                    reconstructed = 1 - means.float().clamp(0, 1)
                    torch.testing.assert_close(reconstructed, details.channel_distances, rtol=0, atol=2**-24)
                a = trace.windows(16, clock="reference")
                self.assertEqual(a.visited_frames[:, 0, -1].tolist(), [6, 6, 0])
                self.assertEqual(a.visited_frames[2, 0, -2].item(), a.total_frames[2, 0, -2].item() - 1)
                for i in range(3):
                    single, path = tz.zimtohrli_details(
                        reference=ref[i], degraded=deg[i], return_alignment=True
                    )
                    self.assertTrue(torch.equal(path.paths, trace.paths[i]))
                    self.assertTrue(torch.equal(path.lengths, trace.lengths[i]))
                    self.assertTrue(torch.equal(single.distance, details.distance[i]))
                    torch.testing.assert_close(path.step_similarity, trace.step_similarity[i],
                                               equal_nan=True, atol=1e-6, rtol=0)
                expected = ref.new_tensor([0.018233954906463623, 0., 0.018233954906463623])
                torch.testing.assert_close(details.distance, expected, rtol=0, atol=2**-24)
                self.assertTrue(torch.equal(details.distance, tz.zimtohrli(deg, ref)))

    def test_alignment_window_boundaries_and_channels(self):
        # Uneven intervals, a partial final frame and more windows than frames.
        ref = torch.zeros(2, 1, 2, 1129)
        deg = ref.clone().requires_grad_()
        details, trace = tz.zimtohrli_details(
            reference=ref, degraded=deg, channel_dim=0, channel_reduction="rms", return_alignment=True
        )
        self.assertEqual(details.distance.shape, (1, 2))
        self.assertEqual(trace.lengths.shape, (1, 2, 2))
        self.assertTrue(details.distance.requires_grad)
        self.assertFalse(trace.step_similarity.requires_grad)
        w = trace.windows(5, clock="reference")
        self.assertEqual(w.step_counts.shape, (1, 2, 2, 5))
        self.assertEqual(w.step_counts[0, 0, 0].tolist(), [1, 0, 1, 0, 1])
        self.assertTrue(torch.equal(w.step_counts, w.total_frames))
        self.assertTrue(torch.equal(w.step_counts, w.visited_frames))
        # The unclamped binary64 means need not be exactly one on identity.
        # Each occupied bin here contains exactly its corresponding step.
        torch.testing.assert_close(
            w.mean_similarity[..., ::2], trace.step_similarity[..., :3], rtol=0, atol=1e-15
        )
        self.assertTrue((details.distance == 0).all())
        self.assertTrue(w.mean_similarity[..., 1::2].isnan().all())
        with self.assertRaises(TypeError):
            trace.windows(2)
        with self.assertRaises(ValueError):
            trace.windows(2, clock="auto")
        for count in (0, 1130):
            with self.assertRaises(ValueError):
                trace.windows(count, clock="reference")
        with self.assertRaises(TypeError):
            trace.windows(True, clock="degraded")
        with self.assertRaises(TypeError):
            tz.zimtohrli_details(reference=ref, degraded=deg, return_alignment=1)

    def test_migration_examples(self):
        # Platform smoke installs a wheel. Refuse to test a checkout shadowing it.
        if os.environ.get("SMOKE_PY"):
            dist_info = metadata.distribution("torchzimtohrli")
            installed = dist_info.locate_file("torchzimtohrli/__init__.py")
            self.assertTrue(Path(tz.__file__).samefile(installed))

        migration, _ = _python_examples("README.md")
        readme = {}
        exec(migration, readme)
        channels = tz.zimtohrli(readme["estimate"], readme["reference"])
        self.assertEqual(channels.shape, (2,))
        self.assertGreater(channels[1].item(), channels[0].item())
        torch.testing.assert_close(readme["per_channel"], channels)
        torch.testing.assert_close(readme["score"], channels.mean())

        guide = {}
        exec(_python_examples("COMPATIBILITY.md")[0], guide)
        channels = tz.zimtohrli(guide["ests"], guide["refs"])
        self.assertEqual(channels.shape, (3, 2))
        torch.testing.assert_close(guide["per_channel"], channels)
        torch.testing.assert_close(guide["details"].channel_distances, channels)
        torch.testing.assert_close(guide["rms"], channels.square().mean(-1).sqrt())
        self.assertFalse(torch.allclose(guide["rms"], channels.mean(-1)))

    def test_documented_api_and_metric(self):
        example, compiled = _python_examples("docs/api.md")
        api = {}
        exec(example, api)
        self.assertEqual(api["score"].dtype, torch.float32)
        self.assertTrue(torch.isfinite(api["pooled"]).all())
        # test_compile_and_dtype.py runs the compiler. Here we check that the example runs.
        torch.manual_seed(0)
        noisy = (torch.rand(480) - 0.5).requires_grad_()
        with mock.patch.object(torch, "compile", lambda model: model):
            exec(compiled, dict(torch=torch, zimtohrli=tz.zimtohrli, model=torch.nn.Identity(),
                                noisy=noisy, clean=noisy.detach() / 2))
        self.assertTrue(noisy.grad.isfinite().all() and noisy.grad.any())
        if HAS_TORCHMETRICS:
            _, metric = _python_examples("README.md")
            batch = {}
            with redirect_stdout(StringIO()):
                exec(metric, batch)
            self.assertTrue(torch.isfinite(batch["preds"].grad).all())
            torch.testing.assert_close(batch["details"].distance, batch["scores"].detach())

    def test_evaluate_recipe(self):
        out = StringIO()
        with redirect_stdout(out):
            ns = runpy.run_path(str(REPO_ROOT / "examples/evaluate.py"), run_name="__main__")
        text = out.getvalue()
        self.assertIn("Stereo mean dissimilarity (preds, target):", text)
        self.assertIn("Approximate MOS (1-5):", text)
        summary = ns["evaluate_batch"](*ns["make_synthetic_batch"]())
        d = summary["distance_mean"]
        self.assertLess(d[0], d[1])
        self.assertLess(d[1], d[2])

    def test_train_recipe(self):
        out = StringIO()
        with redirect_stdout(out):
            ns = runpy.run_path(str(REPO_ROOT / "examples/train.py"), run_name="__main__")
        self.assertIn("Initial Zimtohrli dissimilarity:", out.getvalue())
        res = ns["run_training_demo"](steps=4)
        self.assertLess(res["final_distance"], res["initial_distance"])
        self.assertGreater(res["final_mos"], res["initial_mos"])

    @unittest.skipUnless(
        HAS_TORCHMETRICS and dist.is_available() and dist.is_gloo_available() and sys.platform != "win32",
        "requires torchzimtohrli[metrics] and POSIX gloo",
    )
    def test_distributed_eval_recipe(self):
        cmd = [sys.executable]
        if sys.flags.isolated:
            cmd.append("-I")
        cmd.append(str(REPO_ROOT / "examples/distributed_eval.py"))
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        self.assertEqual(
            result.returncode,
            0,
            f"distributed_eval.py failed\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )
        self.assertIn("Distributed stereo Zimtohrli mean (2 ranks):", result.stdout)

    @unittest.skipUnless(
        HAS_TORCHMETRICS and dist.is_available() and dist.is_gloo_available() and sys.platform != "win32",
        "requires torchzimtohrli[metrics] and POSIX gloo",
    )
    def test_distributed_eval_reports_a_failed_worker(self):
        ns = runpy.run_path(str(REPO_ROOT / "examples/distributed_eval.py"), run_name="distributed_eval_test")
        environment = {k: v for k, v in os.environ.items() if k not in ("RANK", "WORLD_SIZE")}

        def run(codes):
            # Stand in for the two workers. They have exited, each with its own code.
            workers = [mock.Mock(**{"wait.return_value": code, "poll.return_value": code}) for code in codes]
            with (
                mock.patch.dict(os.environ, environment, clear=True),
                mock.patch.object(sys, "argv", ["distributed_eval.py"]),
                mock.patch.object(subprocess, "Popen", side_effect=workers) as start,
            ):
                try:
                    ns["main"]()
                finally:
                    self.assertEqual(start.call_count, 2)

        run((0, 0))
        for codes in ((3, 0), (0, 3), (0, -9)):
            with self.subTest(codes=codes), self.assertRaisesRegex(SystemExit, "Distributed worker exited non-zero"):
                run(codes)

    @unittest.skipUnless(HAS_TORCHMETRICS, "requires torchzimtohrli[metrics]")
    def test_distributed_eval_sets_cuda_device_before_nccl_init(self):
        ns = runpy.run_path(str(REPO_ROOT / "examples/distributed_eval.py"), run_name="distributed_eval_test")
        events: list[tuple[str, object]] = []

        class _StopAfterInit(RuntimeError):
            pass

        def fake_set_device(device: torch.device) -> None:
            events.append(("set_device", device))

        def fake_init_process_group(*, backend: str) -> None:
            events.append(("init_process_group", backend))
            raise _StopAfterInit()

        original_threads = torch.get_num_threads()
        try:
            with (
                mock.patch.dict(os.environ, {"LOCAL_RANK": "3"}),
                mock.patch.object(torch.cuda, "is_available", return_value=True),
                mock.patch.object(torch.cuda, "set_device", side_effect=fake_set_device),
                mock.patch.object(dist, "init_process_group", side_effect=fake_init_process_group),
                self.assertRaises(_StopAfterInit),
            ):
                ns["run_rank"](1, 2)
        finally:
            torch.set_num_threads(original_threads)

        self.assertEqual(torch.get_num_threads(), original_threads)

        self.assertEqual(
            events,
            [
                ("set_device", torch.device("cuda", 3)),
                ("init_process_group", "nccl"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
