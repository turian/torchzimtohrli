"""A seeded random walk over the stateful metric, compared with a plain accumulator.

We drive one Zimtohrli instance through valid and rejected calls, injected
failures, copies, state transfer and dtype changes. After every step we compare
its running sum, waveform count and update count with a Python model whose
per-waveform distances come from the functional API on the same tensors.
"""

import contextlib
import copy
import gc
import io
import pickle
import random
import sys
import traceback

import pytest
import torch

pytest.importorskip("torchmetrics", reason="requires torchzimtohrli[metrics]")

import torchzimtohrli._api as api
import torchzimtohrli.metric as metric_module
from torchzimtohrli import Zimtohrli
from torchzimtohrli.functional import zimtohrli

# Unit roundoff of float32. Every distance is nonnegative, so k float32
# roundings of partial sums bounded by the final sum S give |error| <= k*U*S.
U = 2.0**-24
SHAPES = ((), (1,), (2,), (1, 2), (3, 1), (2, 2))
CONTEXTS = (contextlib.nullcontext, torch.no_grad, torch.inference_mode)
# Stages of _score, the scorer itself and the reduction that forward applies
# after the batch update succeeds. KeyboardInterrupt is not an Exception.
FAULT_SITES = (
    (api, "drive"), (api, "frame_energy"), (api, "perceptual"), (api, "scale_pair"),
    (api, "align"), (api, "nsim"), ("metric", "zimtohrli"), (Zimtohrli, "_reduce_states"),
)
FAULTS = (ArithmeticError, RuntimeError, torch.OutOfMemoryError, KeyboardInterrupt)


class Accumulator:
    """The intended observable state: a sum and two counts."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sum, self.count, self.updates, self.roundings = 0.0, 0, 0, 0

    def add(self, values: torch.Tensor, extra_roundings: int = 0) -> None:
        self.sum += sum(float(v) for v in values.flatten())
        self.count += values.numel()
        self.updates += 1
        self.roundings += values.numel() + extra_roundings


def _batch(rng: random.Random, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    samples = rng.choice((1, 31, 64, 96))
    target = torch.rand(*rng.choice(SHAPES), samples, generator=gen) * 1.8 - 0.9
    kind = rng.randrange(4)
    if kind == 0:
        preds = target.clone()
    elif kind == 1:
        preds = target * rng.uniform(0.0, 1.0)
    elif kind == 2:
        preds = target.roll(rng.randrange(1, 8), dims=-1)
    else:
        preds = (target + 0.1 * torch.randn(target.shape, generator=gen)).clamp(-1, 1)
    return preds, target


def _rejected(rng: random.Random, preds: torch.Tensor, target: torch.Tensor):
    kind = rng.randrange(4)
    if kind == 0:
        return preds.double(), target
    if kind == 1:
        return preds, target + 2
    if kind == 2:
        return preds, torch.cat((target, target), dim=-1)
    bad = preds.clone()
    bad.view(-1)[rng.randrange(bad.numel())] = float("nan")
    return bad, target


def _expected(preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return zimtohrli(preds, target)


def _snapshot(metric: Zimtohrli) -> tuple:
    flags = tuple(
        getattr(metric, name)
        for name in ("_enable_grad", "_to_sync", "_should_unsync", "_is_synced", "compute_on_cpu")
    )
    return (
        metric.sum_distance.clone(), metric.total.clone(), metric.update_count,
        metric._computed, metric._forward_cache, metric._cache, flags,
    )


def _assert_unchanged(metric: Zimtohrli, before: tuple) -> None:
    after = _snapshot(metric)
    assert torch.equal(after[0], before[0]) and torch.equal(after[1], before[1])
    # torch.equal ignores dtype.
    assert after[0].dtype == before[0].dtype and after[1].dtype == before[1].dtype
    assert after[2] == before[2]
    # The cached compute and forward values are the same objects as before.
    assert after[3] is before[3] and after[4] is before[4] and after[5] is before[5]
    assert after[6] == before[6]


def _close(actual: float, expected: float, roundings: int) -> bool:
    if expected != expected:
        return actual != actual
    return abs(actual - expected) <= (roundings + 2) * U * abs(expected)


def _check(metric: Zimtohrli, model: Accumulator) -> None:
    assert metric.update_count == model.updates
    assert metric.total.item() == model.count
    assert _close(metric.sum_distance.item(), model.sum, model.roundings)


def _fresh(persistent: bool = True) -> Zimtohrli:
    metric = Zimtohrli()
    metric.persistent(persistent)
    return metric


def _step(name, metric, model, rng, gen, monkeypatch):
    """Apply one action and return the metric to use from now on."""
    preds, target = _batch(rng, gen)
    if name == "update":
        values = _expected(preds, target)
        metric.update(preds, target)
        model.add(values)
    elif name == "forward":
        values = _expected(preds, target)
        batch = metric(preds, target)
        # Forward reduces the batch state into the running state.
        model.add(values, extra_roundings=1)
        assert _close(batch.item(), values.double().mean().item(), values.numel())
    elif name == "compute":
        value = metric.compute()
        mean = model.sum / model.count if model.count else float("nan")
        assert _close(value.item(), mean, model.roundings + 1)
        # A second call returns the cached object.
        assert metric.compute() is value
    elif name == "reset":
        metric.reset()
        model.reset()
    elif name in ("reject_update", "reject_forward"):
        bad = _rejected(rng, preds, target)
        call = metric.update if name == "reject_update" else metric
        before = _snapshot(metric)
        with pytest.raises((TypeError, ValueError, RuntimeError)):
            call(*bad)
        _assert_unchanged(metric, before)
    elif name in ("fault_update", "fault_forward"):
        owner, attribute = rng.choice(FAULT_SITES)
        if owner == "metric":
            owner = __import__("torchzimtohrli.metric", fromlist=["zimtohrli"])
        fault = rng.choice(FAULTS)

        def raise_fault(*args, **kwargs):
            raise fault("injected")

        call = metric.update if name == "fault_update" else metric
        before = _snapshot(metric)
        with monkeypatch.context() as patch:
            patch.setattr(owner, attribute, raise_fault)
            try:
                call(preds, target)
            except fault:
                pass
            else:
                # Only forward reduces states, so update never reaches that site.
                assert attribute == "_reduce_states" and name == "fault_update"
                model.add(_expected(preds, target))
                return metric
        _assert_unchanged(metric, before)
    elif name in ("deepcopy", "clone", "pickle", "torch_save"):
        if name == "deepcopy":
            other = copy.deepcopy(metric)
        elif name == "clone":
            other = metric.clone()
        elif name == "pickle":
            other = pickle.loads(pickle.dumps(metric))
        else:
            buffer = io.BytesIO()
            torch.save(metric, buffer)
            buffer.seek(0)
            other = torch.load(buffer, weights_only=False)
        assert torch.equal(other.sum_distance, metric.sum_distance)
        assert torch.equal(other.total, metric.total)
        assert other.update_count == metric.update_count
        assert other.sum_distance.data_ptr() != metric.sum_distance.data_ptr()
        metric = other
    elif name == "load_state_dict":
        receiver, updated = _fresh(), rng.random() < 0.5
        if updated:
            receiver.update(preds, target)
            receiver.compute()
        receiver.load_state_dict(metric.state_dict())
        # TorchMetrics transfers the states but keeps the receiver's own
        # update count: one if we updated it above, otherwise none.
        model.updates = int(updated)
        metric = receiver
    elif name == "merge_state":
        donor, donated = _fresh(), Accumulator()
        for _ in range(rng.randrange(3)):
            p, t = _batch(rng, gen)
            donated.add(_expected(p, t))
            donor.update(p, t)
        metric.merge_state(donor if rng.random() < 0.5 else donor.metric_state)
        model.sum += donated.sum
        model.count += donated.count
        model.roundings += donated.roundings + 1
    elif name == "double_float":
        dtype = metric.sum_distance.dtype
        assert metric.double() is metric and metric.float() is metric
        assert metric.sum_distance.dtype == dtype
    elif name == "set_dtype":
        dtype = rng.choice((torch.float16, torch.bfloat16, torch.float32, torch.float64))
        metric = metric.set_dtype(dtype)
        assert metric.sum_distance.dtype == torch.float64
        assert metric.total.dtype == torch.int64
    elif name == "to_cpu":
        metric = metric.to(torch.device("cpu"))
    else:
        raise AssertionError(name)
    return metric


STEPS = {
    "update": 5, "forward": 5, "compute": 4, "reset": 1, "reject_update": 2,
    "reject_forward": 2, "fault_update": 2, "fault_forward": 2, "deepcopy": 1, "clone": 1,
    "pickle": 1, "torch_save": 1, "load_state_dict": 1, "merge_state": 2, "double_float": 1,
    "set_dtype": 1, "to_cpu": 1,
}


@pytest.mark.filterwarnings("ignore:The ``compute`` method:UserWarning")
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_walk_matches_plain_accumulator(seed, monkeypatch):
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    metric, model = _fresh(), Accumulator()
    names, weights = zip(*STEPS.items(), strict=True)
    history = []
    for _ in range(300):
        name = rng.choices(names, weights)[0]
        context = rng.choice(CONTEXTS)
        history.append(f"{name}@{context.__name__}")
        try:
            with context():
                metric = _step(name, metric, model, rng, gen, monkeypatch)
            _check(metric, model)
        except BaseException as error:
            raise AssertionError(f"seed {seed}, step {len(history)}: {history[-12:]}") from error
    # Every recorded step type ran at least once in each walk.
    assert {entry.split("@")[0] for entry in history} == set(STEPS)
    value = metric.compute()
    assert _close(value.item(), model.sum / model.count if model.count else float("nan"),
                  model.roundings + 1)


class Interruptible(Zimtohrli):
    """Raise KeyboardInterrupt once at a chosen point after scoring.

    A pending signal handler runs at the next Python call, so an interrupt
    can arrive after the totals change: between the two stores in update,
    or after update returns inside the TorchMetrics wrapper.
    """

    armed: str | None = None
    inside_update = False

    def update(self, preds, target):
        self.inside_update = True
        try:
            super().update(preds, target)
        finally:
            self.inside_update = False
        if self.armed == "after_update":
            self.armed = None
            raise KeyboardInterrupt

    def __setattr__(self, name, value):
        # Forward also stores total in reset(), so we wait for update's store.
        # "next_total_store" fires on any store, for example during a merge.
        if name == "total" and (
            (self.armed == "between_stores" and self.inside_update)
            or self.armed == "next_total_store"
        ):
            self.armed = None
            raise KeyboardInterrupt
        super().__setattr__(name, value)


@pytest.mark.parametrize("site", ["scoring", "between_stores", "after_update"])
@pytest.mark.parametrize("use_forward", [False, True], ids=["update", "forward"])
def test_interrupt_preserves_the_previous_state(use_forward, site, monkeypatch):
    # An interrupt anywhere in the call leaves the state before the call:
    # totals, update count and the cached mean, which stays consistent.
    # https://github.com/turian/torchzimtohrli/issues/205
    gen = torch.Generator().manual_seed(0)
    target = torch.rand(3, 96, generator=gen) * 1.6 - 0.8
    metric = Interruptible()
    metric.update(0.5 * target[:2], target[:2])
    cached = metric.compute()
    before = _snapshot(metric)

    scored = []

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    def counted(*args, **kwargs):
        scored.append(1)
        return nsim(*args, **kwargs)

    nsim = api.nsim
    if site == "scoring":
        monkeypatch.setattr(api, "nsim", interrupt)
    else:
        monkeypatch.setattr(api, "nsim", counted)
        metric.armed = site
    with pytest.raises(KeyboardInterrupt):
        (metric if use_forward else metric.update)(target, target.roll(5, -1))
    assert metric.armed is None
    # The two later sites fire after the batch has been scored.
    assert len(scored) == (0 if site == "scoring" else 1)
    _assert_unchanged(metric, before)
    assert metric.compute() is cached
    torch.testing.assert_close(cached, (metric.sum_distance / metric.total).float(), rtol=0, atol=0)


@pytest.mark.parametrize("failure", ["missing_state", "interrupt"])
def test_failed_merge_preserves_the_previous_state(failure):
    gen = torch.Generator().manual_seed(0)
    target = torch.rand(2, 96, generator=gen) * 1.6 - 0.8
    metric, donor = Interruptible(), Zimtohrli()
    metric.update(0.5 * target, target)
    donor.update(target, target.roll(5, -1))
    cached = metric.compute()
    before = _snapshot(metric)
    if failure == "missing_state":
        # TorchMetrics adds sum_distance before it finds total missing.
        incoming, error = {"sum_distance": donor.sum_distance}, ValueError
    else:
        incoming, error = donor.metric_state, KeyboardInterrupt
        metric.armed = "next_total_store"
    with pytest.raises(error):
        metric.merge_state(incoming)
    _assert_unchanged(metric, before)
    assert metric.compute() is cached


def test_an_abandoned_restore_context_changes_nothing():
    # An interrupt can leave a restore context entered but never exited.
    # Releasing it later must not write its old snapshot back.
    gen = torch.Generator().manual_seed(0)
    target = torch.rand(2, 96, generator=gen) * 1.6 - 0.8
    metric = Zimtohrli()
    context = metric._restore_on_error()
    context.__enter__()
    metric.update(0.5 * target, target)
    context = None
    gc.collect()
    assert metric.total.item() == 2 and metric.update_count == 1


@pytest.mark.parametrize("use_forward", [False, True], ids=["update", "forward"])
def test_interrupt_on_entering_restore_exit_is_atomic(use_forward, monkeypatch):
    # A pending signal handler runs when __exit__ is entered, before it can
    # restore. The innermost restore context is then abandoned, and the
    # traceback keeps it alive until the caller drops the exception.
    gen = torch.Generator().manual_seed(0)
    target = torch.rand(4, 96, generator=gen) * 1.6 - 0.8
    metric = Zimtohrli()
    metric.update(0.5 * target[:2], target[:2])
    restore = Zimtohrli._restore_on_error
    pending = [True]

    class InterruptedExit:
        def __init__(self, inner):
            self.inner = inner

        def __enter__(self):
            return self.inner.__enter__()

        def __exit__(self, *exc):
            if pending:
                pending.clear()
                raise KeyboardInterrupt
            return self.inner.__exit__(*exc)

    def interrupted(self):
        return InterruptedExit(restore(self))

    monkeypatch.setattr(Zimtohrli, "_restore_on_error", interrupted)
    kept = None
    try:
        (metric if use_forward else metric.update)(target[:3], target[:3].roll(5, -1))
    except KeyboardInterrupt as error:
        kept = error
    monkeypatch.undo()
    assert kept is not None and not pending
    # Update has finished and commits. Forward's outer context rolls back.
    expected = (2, 1) if use_forward else (5, 2)
    assert (metric.total.item(), metric.update_count) == expected
    metric.update(target, target)
    after = metric.sum_distance.clone(), metric.total.item(), metric.update_count
    kept = None
    gc.collect()
    assert torch.equal(metric.sum_distance, after[0])
    assert (metric.total.item(), metric.update_count) == after[1:]


def _fast_stub_score(
    preds: torch.Tensor, target: torch.Tensor, fs: int = 48_000, **kwargs
) -> torch.Tensor:
    # Exercise a nested no_grad block like _api._score without the full DSP loop.
    with torch.no_grad():
        _ = preds.shape
    return (preds - target).square().mean(dim=-1)


def _run_traced(trace, call, *args):
    """Trace one call with the garbage collector paused.

    A collection runs cleanup code for objects that earlier tests left behind. Its
    trace events would move every later stop, so a replay could end before its stop.
    A context manager would add events of its own at the end.
    """
    was_enabled = gc.isenabled()
    gc.disable()
    sys.settrace(trace)
    try:
        return call(*args)
    finally:
        sys.settrace(None)
        if was_enabled:
            gc.enable()


def _trace_points(invoke, metric: Zimtohrli) -> list[tuple[str, str, int, str]]:
    points: list[tuple[str, str, int, str]] = []

    def record(frame, event, arg):
        if event in ("call", "line", "return"):
            filename = frame.f_code.co_filename.rsplit("/", 1)[-1]
            points.append((filename, frame.f_code.co_name, frame.f_lineno, event))
        return record

    _run_traced(record, invoke, metric)
    return points


def _repeatable_points(invoke, make_metric, context) -> list[tuple[str, str, int, str]]:
    """Trace until two consecutive runs agree, so every chosen stop is reached."""
    previous = None
    for _ in range(5):
        gc.collect()
        metric = make_metric()
        with context():
            points = _trace_points(invoke, metric)
        if points == previous:
            return points
        previous = points
    pytest.fail("the traced events did not repeat in five runs")


def _interrupt_stops(points) -> list[int]:
    """Every event in metric.py and grad_mode.py, every 10th elsewhere, and the last three."""
    return [
        index
        for index, (filename, _, _, _) in enumerate(points, 1)
        if filename in ("metric.py", "grad_mode.py") or index % 10 == 0 or index > len(points) - 3
    ]


def _interrupt_at(invoke, metric: Zimtohrli, stop: int) -> KeyboardInterrupt | None:
    """Raise KeyboardInterrupt at one trace event and return what the caller catches."""
    seen = 0

    def interrupt(frame, event, arg):
        nonlocal seen
        if event in ("call", "line", "return"):
            seen += 1
            if seen == stop:
                sys.settrace(None)
                raise KeyboardInterrupt
        return interrupt

    try:
        _run_traced(interrupt, invoke, metric)
    except KeyboardInterrupt as error:
        return error
    return None


def _losing_late_interrupts(call):
    """Swallow an interrupt that arrives as call returns, after its work is done."""
    def losing(self, *args, **kwargs):
        count = self.update_count
        try:
            return call(self, *args, **kwargs)
        except KeyboardInterrupt as error:
            # Python versions differ on whether a frame interrupted as it returns is listed.
            names = [name for _, _, name, _ in traceback.extract_tb(error.__traceback__)]
            if self.update_count > count and len([n for n in names if n != "interrupt"]) <= 2:
                return None
            raise
    return losing


def _modes() -> tuple[bool, bool]:
    return torch.is_inference_mode_enabled(), torch.is_grad_enabled()


@pytest.mark.parametrize("caller", ["grad", "no_grad", "inference"])
@pytest.mark.parametrize(
    "mode", ["forward", "update", "forward_sync", "merge_state", "reset", "construct"]
)
def test_interrupt_sweep_preserves_grad_mode_and_state(mode, caller, monkeypatch):
    # Sweeping every trace point inside metric.py and torch's grad_mode.py
    # (plus a 1-in-10 sample elsewhere and the last three) hits TorchMetrics'
    # set_grad_enabled and no_grad transitions as well as the restore path.
    # https://github.com/turian/torchzimtohrli/issues/224
    # An inference-mode caller also reaches every exit from inference mode.
    # The interrupt is caught outside the caller's block, where a guard that the
    # traceback kept alive would switch the thread back into inference mode.
    # https://github.com/turian/torchzimtohrli/issues/257
    grad_enabled = caller != "no_grad"  # The mode around the caller's block.
    context = torch.inference_mode if caller == "inference" else contextlib.nullcontext
    monkeypatch.setattr(metric_module, "zimtohrli", _fast_stub_score)
    preds = torch.tensor([0.2, -0.3])
    target = torch.tensor([0.0, 0.1])
    next_preds = torch.tensor([-0.4, 0.5])
    next_target = torch.tensor([0.1, -0.2])
    sync = mode == "forward_sync"

    def make_metric() -> Zimtohrli:
        metric = Zimtohrli(
            dist_sync_on_step=sync,
            distributed_available_fn=(lambda: True) if sync else None,
            dist_sync_fn=(lambda value, group=None: [value]) if sync else None,
        )
        metric.update(preds, target)
        metric.compute()
        return metric

    donor = make_metric()
    if mode in ("forward", "forward_sync"):
        invoke = lambda m: m(next_preds, next_target)  # noqa: E731
        expected_delta = (float(_fast_stub_score(next_preds, next_target)), 1, 1)
    elif mode == "update":
        invoke = lambda m: m.update(next_preds, next_target)  # noqa: E731
        expected_delta = (float(_fast_stub_score(next_preds, next_target)), 1, 1)
    elif mode == "merge_state":
        invoke = lambda m: m.merge_state(donor)  # noqa: E731
        expected_delta = (float(donor.sum_distance), int(donor.total), 0)
    elif mode == "reset":
        invoke = lambda m: m.reset()  # noqa: E731
        expected_delta = (-float(donor.sum_distance), -int(donor.total), -donor.update_count)
    else:
        invoke = lambda m: Zimtohrli()  # noqa: E731
        expected_delta = None  # The existing metric is not touched.

    saved_grad = torch.is_grad_enabled()
    try:
        torch.set_grad_enabled(grad_enabled)
        # Warm up any one-time lazy imports or caches before counting trace events.
        with context():
            invoke(make_metric())
        points = _repeatable_points(invoke, make_metric, context)
        selected = _interrupt_stops(points)
        assert selected
        for stop in selected:
            torch.set_grad_enabled(grad_enabled)
            metric = make_metric()
            before = _snapshot(metric)
            with context():
                kept = _interrupt_at(invoke, metric, stop)
                inside = _modes()
            where = f"{mode}@{stop} ({points[stop - 1]})"
            assert kept is not None, f"{where} swallowed KeyboardInterrupt"
            with context():
                entry = _modes()
            assert inside == entry, f"{where} changed (inference, grad) inside the caller's block"
            assert _modes() == (False, grad_enabled), f"{where} left the modes changed"
            kept = None  # The traceback can hold the last reference to a mode guard.
            gc.collect(0)
            assert _modes() == (False, grad_enabled), f"{where} changed modes on release"
            assert not metric.sum_distance.is_inference() and not metric.total.is_inference()
            if metric.total.item() == before[1].item():
                _assert_unchanged(metric, before)
            else:
                delta_sum, delta_total, delta_updates = expected_delta
                assert metric.total.item() == before[1].item() + delta_total
                assert metric.update_count == before[2] + delta_updates
                torch.testing.assert_close(
                    metric.sum_distance, before[0] + delta_sum, rtol=1e-6, atol=1e-6
                )
                assert not metric._enable_grad and not metric._is_synced
                if isinstance(metric._forward_cache, torch.Tensor):
                    assert not metric._forward_cache.requires_grad
            # Verify the metric remains usable after the interrupted call.
            if stop % 25 == 0:
                before_followup = metric.total.item()
                metric.update(preds, target)
                assert metric.total.item() == before_followup + 1
    finally:
        torch.set_grad_enabled(saved_grad)


def test_interrupt_sweep_notices_an_interrupt_lost_at_the_very_end(monkeypatch):
    # Negative control for the sweep above, whatever the number of events.
    class LosesForward(Zimtohrli):
        __call__ = _losing_late_interrupts(Zimtohrli.__call__)

    class LosesUpdate(Zimtohrli):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            update = self.update
            self.update = _losing_late_interrupts(lambda _, *args: update(*args)).__get__(self)

    monkeypatch.setattr(metric_module, "zimtohrli", _fast_stub_score)
    preds, target = torch.tensor([0.2, -0.3]), torch.tensor([0.0, 0.1])
    sync = {"dist_sync_on_step": True, "distributed_available_fn": lambda: True,
            "dist_sync_fn": lambda value, group=None: [value]}
    for mode, broken, kwargs, invoke in (
        ("forward", LosesForward, {}, lambda m: m(preds, target)),
        ("forward_sync", LosesForward, sync, lambda m: m(preds, target)),
        ("update", LosesUpdate, {}, lambda m: m.update(preds, target)),
    ):
        for cls in (broken, Zimtohrli):
            invoke(cls(**kwargs))
            points = _repeatable_points(
                invoke, lambda: cls(**kwargs), contextlib.nullcontext
            )
            late = [stop for stop in _interrupt_stops(points) if stop > len(points) - 3]
            assert len(late) == 3
            raised = [_interrupt_at(invoke, cls(**kwargs), stop) is not None for stop in late]
            assert all(raised) == (cls is not broken), (mode, cls.__name__, raised)


def test_tracing_pauses_the_garbage_collector():
    def interrupted(_):
        enabled.append(gc.isenabled())
        raise KeyboardInterrupt

    enabled = []
    assert gc.isenabled()
    _trace_points(lambda _: enabled.append(gc.isenabled()), None)
    assert enabled == [False] and gc.isenabled()
    assert _interrupt_at(interrupted, None, 0) is not None
    assert enabled == [False, False] and gc.isenabled()


@pytest.mark.parametrize("use_forward", [True, False], ids=["forward", "update"])
def test_second_interrupt_uses_single_dict_restore(use_forward, monkeypatch):
    # With a first interrupt in scoring and a second at every later trace point,
    # single-assignment restoration keeps the unrestored window to <= 5 points
    # (4 measured on CPython 3.13, with one spare for other versions) and never leaves a half-restored mix of old and new state.
    # https://github.com/turian/torchzimtohrli/issues/224
    preds = torch.tensor([0.2, -0.3])
    target = torch.tensor([0.0, 0.1])

    def make_metric() -> Zimtohrli:
        monkeypatch.setattr(metric_module, "zimtohrli", _fast_stub_score)
        metric = Zimtohrli()
        metric.update(preds, target)
        metric.compute()
        return metric

    call = (lambda m: m(preds, target)) if use_forward else (lambda m: m.update(preds, target))
    saved_grad = torch.is_grad_enabled()
    try:
        armed = False
        unwind_points = []

        def record(frame, event, arg):
            if armed and event in ("call", "line", "return"):
                unwind_points.append((frame.f_code.co_name, frame.f_lineno, event))
            return record

        def first_interrupt(*args, **kwargs):
            nonlocal armed
            armed = True
            raise KeyboardInterrupt

        probe = make_metric()
        monkeypatch.setattr(metric_module, "zimtohrli", first_interrupt)
        with contextlib.suppress(KeyboardInterrupt):
            _run_traced(record, call, probe)
        assert unwind_points

        unrestored = 0
        for stop in range(1, len(unwind_points) + 1):
            torch.set_grad_enabled(True)
            metric = make_metric()
            before = _snapshot(metric)
            armed = False
            seen = 0

            def second_interrupt(frame, event, arg):
                nonlocal seen
                if armed and event in ("call", "line", "return"):
                    seen += 1
                    if seen == stop:
                        sys.settrace(None)
                        raise KeyboardInterrupt
                return second_interrupt

            monkeypatch.setattr(metric_module, "zimtohrli", first_interrupt)
            with contextlib.suppress(KeyboardInterrupt):
                _run_traced(second_interrupt, call, metric)

            same_sum = torch.equal(metric.sum_distance, before[0])
            same_total = torch.equal(metric.total, before[1])
            same_count = metric.update_count == before[2]
            same_cached = metric._computed is before[3] and metric._forward_cache is before[4]
            if same_sum and same_total and same_count and same_cached:
                _assert_unchanged(metric, before)
            else:
                unrestored += 1
                # Forward's unrestored worst case is the temporary empty batch state;
                # update's is the pre-update incremented count with old totals.
                if use_forward:
                    assert metric.total.item() == 0 and metric.update_count == 0
                else:
                    assert same_sum and same_total and metric.update_count == before[2] + 1
        assert unrestored <= 5, (use_forward, unrestored, len(unwind_points))
    finally:
        torch.set_grad_enabled(saved_grad)


@pytest.mark.parametrize("grad_enabled", [True, False], ids=["grad", "no_grad"])
@pytest.mark.parametrize("use_forward", [True, False], ids=["forward", "update"])
def test_generator_exit_restores_state_and_grad_mode(use_forward, grad_enabled, monkeypatch):
    preds = torch.tensor([0.2, -0.3])
    target = torch.tensor([0.0, 0.1])
    monkeypatch.setattr(metric_module, "zimtohrli", _fast_stub_score)
    metric = Zimtohrli()
    metric.update(preds, target)
    metric.compute()
    before = _snapshot(metric)

    def raise_gen_exit(*args, **kwargs):
        raise GeneratorExit

    monkeypatch.setattr(metric_module, "zimtohrli", raise_gen_exit)
    saved_grad = torch.is_grad_enabled()
    try:
        torch.set_grad_enabled(grad_enabled)
        with pytest.raises(GeneratorExit):
            (metric if use_forward else metric.update)(preds, target)
        assert torch.is_grad_enabled() == grad_enabled
        _assert_unchanged(metric, before)
    finally:
        torch.set_grad_enabled(saved_grad)
