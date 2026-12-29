"""torch.func wrappers must not survive in Zimtohrli metric state."""

from __future__ import annotations

from collections import OrderedDict
import copy
import copyreg
import pickle
import sys
import threading

import pytest
import torch

from torchzimtohrli import zimtohrli

pytest.importorskip("torchmetrics")

from torchmetrics import MetricCollection  # noqa: E402
from torchmetrics.utilities.exceptions import TorchMetricsUserError  # noqa: E402

from torchzimtohrli import metric as metric_module  # noqa: E402
from torchzimtohrli.metric import Zimtohrli  # noqa: E402


def _pair() -> tuple[torch.Tensor, torch.Tensor]:
    reference = torch.linspace(-0.75, 0.75, 1024, dtype=torch.float32)
    return (reference.roll(5) * 0.65).contiguous(), reference


def _source() -> Zimtohrli:
    metric = Zimtohrli()
    metric.update(*_pair())
    return metric


_OPERATIONS = {
    "construct": lambda metric, source: Zimtohrli(),
    "update": lambda metric, source: metric.update(*_pair()),
    "forward": lambda metric, source: metric(*_pair()),
    "compute": lambda metric, source: metric.compute(),
    "reset": lambda metric, source: (metric.reset(), metric.update(*_pair())),
    "merge": lambda metric, source: metric.merge_state(source),
    "cast": lambda metric, source: metric.to(torch.float32),
    "clone each state": lambda metric, source: metric._apply(torch.clone),
    "load": lambda metric, source: metric.load_state_dict(source.state_dict()),
    "refused load": lambda metric, source: _refused_load(metric, source.state_dict()),
    "load through a parent": lambda metric, source: _parent(metric).load_state_dict(_parent(source).state_dict()),
    "sync": lambda metric, source: metric.sync(
        dist_sync_fn=lambda value, group=None: [value.clone()], distributed_available=lambda: True),
}


def _refused_load(metric: Zimtohrli, state: dict) -> None:
    # PyTorch refuses the key only after it has loaded our state, so we put the old totals back.
    with pytest.raises(RuntimeError, match="Unexpected key"):
        metric.load_state_dict({**state, "other": torch.tensor(0.0)})


_TRANSFORMS = {
    "grad": lambda body: torch.func.grad(body)(torch.tensor(0.0)),
    "jvp": lambda body: torch.func.jvp(body, (torch.tensor(0.0),), (torch.tensor(1.0),)),
}


def _assert_plain(metric: Zimtohrli) -> None:
    states = [
        metric.sum_distance,
        metric.total,
        *metric._defaults.values(),
        metric._computed,
        metric._forward_cache,
    ]
    for state in states:
        if isinstance(state, torch.Tensor):
            assert not torch._C._functorch.is_functorch_wrapped_tensor(state)
    copy.deepcopy(metric)
    pickle.dumps(metric)
    metric.compute().numpy()


@pytest.mark.parametrize("operation", _OPERATIONS)
@pytest.mark.parametrize("transform", _TRANSFORMS)
def test_state_written_inside_a_transform_holds_no_wrappers(transform, operation):
    metric = Zimtohrli()
    metric.update(*_pair())
    source = _source()  # Built outside, so the merge itself runs in the transform.
    source.persistent(True)
    metric.persistent(True)
    made = []

    def body(value):
        made.append(_OPERATIONS[operation](metric, source))
        return value * 2

    _TRANSFORMS[transform](body)
    if operation == "construct":
        metric = made[0]
        # The update would remove a wrapper.
        for state in (metric.sum_distance, metric.total, *metric._defaults.values()):
            assert not torch._C._functorch.is_functorch_wrapped_tensor(state)
        metric.update(*_pair())
    if operation == "sync":
        # A synchronized metric also keeps its own totals, which unsync() puts back.
        for state in (metric.sum_distance, metric.total, *metric._cache.values()):
            assert not torch._C._functorch.is_functorch_wrapped_tensor(state)
        metric.unsync()
    _assert_plain(metric)
    assert metric.total.item() == (2 if operation in ("update", "forward", "merge") else 1)


def test_forward_keeps_its_derivative_inside_transforms():
    estimate, reference = _pair()
    leaf = estimate.clone().requires_grad_()
    (expected,) = torch.autograd.grad(zimtohrli(leaf, reference), leaf)
    assert expected.any()

    metric = Zimtohrli()
    actual = torch.func.grad(lambda x: metric(x, reference))(estimate)
    assert torch.equal(actual, expected)
    _assert_plain(metric)

    direction = torch.ones_like(estimate)
    _, tangent = torch.func.jvp(
        lambda x: metric(x, reference), (estimate,), (direction,)
    )
    torch.testing.assert_close(tangent, expected.sum(), rtol=1e-4, atol=1e-7)
    _assert_plain(metric)
    assert metric.total.item() == 2


@pytest.mark.parametrize("transform", _TRANSFORMS)
def test_refused_unsync_inside_a_transform_keeps_the_wrappers_out(transform):
    metric = _source()
    refused = []

    def body(value):
        try:
            metric.unsync()  # Nothing was synced.
        except TorchMetricsUserError:
            refused.append(True)
        return value * 2

    _TRANSFORMS[transform](body)
    assert refused == [True]
    _assert_plain(metric)


def test_missing_unwrapper_keeps_the_state_tensor(monkeypatch):
    monkeypatch.setattr(metric_module, "_get_unwrapped", lambda _: None)
    seen = []

    def body(value):
        seen.append(metric_module._unwrapped(value) is value)
        return value * 2

    torch.func.grad(body)(torch.tensor(0.0))
    assert seen == [True]


def _parent(metric: Zimtohrli) -> torch.nn.ModuleDict:
    return torch.nn.ModuleDict({"metric": metric})


def _loaded(state: dict) -> Zimtohrli:
    parent = _parent(Zimtohrli())
    parent.load_state_dict(state)
    return parent["metric"]


# What runs inside the transform, and what then makes its result a metric.
_COPIES = {
    "deepcopy": (copy.deepcopy, lambda copied: copied),
    "clone": (lambda metric: metric.clone(), lambda copied: copied),
    "state_dict": (lambda metric: metric.state_dict(prefix="metric."), _loaded),
    "parent-deepcopy": (lambda metric: copy.deepcopy(_parent(metric))["metric"], lambda copied: copied),
    "parent-state_dict": (lambda metric: _parent(metric).state_dict(), _loaded),
    "collection-clone": (
        lambda metric: MetricCollection({"metric": metric}).clone()["metric"], lambda copied: copied),
}


@pytest.mark.parametrize("copies", _COPIES)
@pytest.mark.parametrize("transform", ["functionalize", "grad", "jvp", "vmap"])
def test_copies_made_inside_a_transform_hold_the_totals(transform, copies):
    metric = Zimtohrli()
    metric.persistent(True)
    metric.merge_state({"sum_distance": torch.tensor(1.5, dtype=torch.float64), "total": torch.tensor(2)})
    make, finish = _COPIES[copies]
    made = []

    def body(value):
        made.append(make(metric))
        return value * 2

    one = torch.ones(())
    if transform == "functionalize":
        torch.func.functionalize(body)(one)
    elif transform == "vmap":
        torch.func.vmap(body)(one[None])
    else:
        _TRANSFORMS[transform](body)
    copied = finish(made[0])
    _assert_plain(copied)
    assert (copied.sum_distance.item(), copied.total.item()) == (1.5, 2)
    assert [default.item() for default in copied._defaults.values()] == [0, 0]
    # The copy owns its totals, and works as a metric.
    copied.merge_state(metric)
    assert (metric.total.item(), copied.total.item()) == (2, 4)
    assert copied.compute().item() == 0.75


def test_a_shared_metric_is_copied_once():
    metric = _source()
    first, second = copy.deepcopy([metric, metric])
    assert first is second and first is not metric


@pytest.mark.skipif(sys.version_info >= (3, 15), reason="torch.compile is not supported on 3.15+")
@pytest.mark.parametrize("how", ["alone", "parent", "AveragedModel"])
def test_a_copied_compiled_metric_stays_compiled(how):
    metric = Zimtohrli()
    metric.persistent(True)
    metric.merge_state({"sum_distance": torch.tensor(1.5, dtype=torch.float64), "total": torch.tensor(2)})
    compiled = torch.compile(metric, backend="eager")
    if how == "alone":
        assert type(copy.deepcopy(compiled)) is type(compiled)
        return
    parent = _parent(compiled)
    copied = copy.deepcopy(parent) if how == "parent" else torch.optim.swa_utils.AveragedModel(parent).module
    assert type(copied["metric"]) is type(compiled)
    copied["metric"].reset()
    copied.load_state_dict(parent.state_dict())
    assert (copied["metric"].total.item(), copied["metric"].compute().item()) == (2, 0.75)


@pytest.mark.skipif(sys.version_info >= (3, 15), reason="torch.compile is not supported on 3.15+")
@pytest.mark.parametrize("make", [copy.deepcopy, Zimtohrli.state_dict])
@pytest.mark.parametrize(("transform", "expected"), [(torch.func.vmap, 1.0), (torch.func.jacrev, 2.0)])
def test_a_copy_in_compiled_code_keeps_the_totals_and_the_gradient(transform, expected, make, request):
    metric = Zimtohrli()
    metric.persistent(True)
    metric.merge_state({"sum_distance": torch.tensor(1.5, dtype=torch.float64), "total": torch.tensor(2)})
    made = []

    def body(value):
        squared = (value * value).sum()
        made.append(make(metric))
        return squared

    request.addfinalizer(lambda: torch._dynamo.reset())
    try:
        result = torch.compile(lambda value: transform(body)(value), backend="aot_eager")(torch.ones(3))
    except RuntimeError as error:  # We refuse a pullback that PyTorch before 2.12 would lose.
        assert "zero gradient" in str(error) and transform is torch.func.jacrev
        return
    assert result.tolist() == [expected] * 3
    total = made[0]["total"] if isinstance(made[0], dict) else made[0].total
    assert total.item() == 2


@pytest.mark.skipif(sys.version_info >= (3, 15), reason="torch.compile is not supported on 3.15+")
@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
@pytest.mark.parametrize("inside_a_parent", [False, True])
def test_compiled_code_can_load_a_checkpoint(inside_a_parent, backend, request):
    metric = Zimtohrli()
    module = torch.nn.ModuleDict({"metric": metric}) if inside_a_parent else metric
    prefix = "metric." if inside_a_parent else ""
    saved = {prefix + "sum_distance": torch.tensor(1.5, dtype=torch.float64), prefix + "total": torch.tensor(2)}

    def step(value):
        module.load_state_dict(saved)
        return value * 2

    request.addfinalizer(lambda: torch._dynamo.reset())
    assert torch.compile(step, backend=backend)(torch.ones(2)).tolist() == [2.0, 2.0]
    assert (metric.total.item(), metric.compute().item()) == (2, 0.75)


class _OwnReduce(Zimtohrli):
    def __reduce_ex__(self, protocol):
        return copyreg.__newobj__, (type(self),), self.__getstate__()


@pytest.mark.skipif(sys.version_info >= (3, 15), reason="torch.compile is not supported on 3.15+")
def test_compiled_code_inside_functionalize_refuses_a_copy_it_would_get_wrong(request):
    metric = _OwnReduce()
    metric.merge_state({"sum_distance": torch.tensor(1.5, dtype=torch.float64), "total": torch.tensor(2)})
    made = []

    def body(value):
        made.append(copy.deepcopy(metric))
        return value * 2

    request.addfinalizer(lambda: torch._dynamo.reset())
    with pytest.raises(RuntimeError, match="cannot copy this metric inside torch.func.functionalize"):
        torch.func.functionalize(torch.compile(body, backend="eager"))(torch.ones(2))
    assert made == []


class _Locked(Zimtohrli):
    def __init__(self):
        super().__init__()
        self.lock = threading.Lock()

    def __reduce__(self):
        return _Locked, ()


class _Tagged(Zimtohrli):
    def __new__(cls, tag):
        return super().__new__(cls)

    def __init__(self, tag):
        super().__init__()

    def __getnewargs__(self):
        return ("tag",)


class _Rebuilt(Zimtohrli):
    def __getstate__(self):
        return {key: value for key, value in super().__getstate__().items() if key != "lock"}

    def __setstate__(self, state):
        super().__setstate__({**state, "lock": threading.Lock()})


class _Edited(Zimtohrli):
    def __init__(self):
        super().__init__()
        self.lock = threading.Lock()

    def __reduce_ex__(self, protocol):
        reduced = super().__reduce_ex__(protocol)
        del reduced[2]["lock"]
        reduced[2]["mark"] = 1
        return reduced


@pytest.mark.parametrize("inside", [False, True])
@pytest.mark.parametrize(
    ("subclass", "args", "total"), [(_Locked, (), 0), (_Tagged, ("tag",), 2), (_Rebuilt, (), 2), (_Edited, (), 2)]
)
def test_a_subclass_decides_how_it_is_copied(subclass, args, total, inside):
    metric = subclass(*args)
    metric.merge_state({"sum_distance": torch.tensor(1.5, dtype=torch.float64), "total": torch.tensor(2)})
    made = []

    def body(value):
        made.append(copy.deepcopy(metric))
        return value

    (torch.func.functionalize(body) if inside else body)(torch.ones(()))
    assert (type(made[0]), made[0].total.item()) == (subclass, total)
    assert hasattr(made[0], "lock") == (subclass not in (_Tagged, _Edited))
    assert hasattr(made[0], "mark") == (subclass is _Edited)


class _KeepsOne(dict):
    """A state that shares the value of ``kept`` with its copies."""

    def __deepcopy__(self, memo):
        return _KeepsOne({key: value if key == "kept" else copy.deepcopy(value, memo) for key, value in self.items()})


class _Linked(dict):
    """A state whose attribute points back at it."""

    def __init__(self, *args):
        super().__init__(*args)
        self.me = self


class _Counted(dict):
    """A state that counts the calls of ``__copy__`` and ``clear``."""

    calls = 0

    def __copy__(self):
        type(self).calls += 1
        return _Counted(self)

    def clear(self):
        type(self).calls += 1
        super().clear()


class _OwnState(Zimtohrli):
    """A metric that chooses the type of its state, and records the state it gets back."""

    kind = dict

    def __getstate__(self):
        return self.kind(super().__getstate__())

    def __setstate__(self, state):
        super().__setstate__(state)
        self.__dict__["got"] = state


@pytest.mark.parametrize("transform", [None, torch.func.functionalize, torch.func.vmap, torch.func.grad])
@pytest.mark.parametrize("kind", [dict, OrderedDict, _KeepsOne, _Linked, _Counted])
def test_a_state_of_another_type_is_copied_the_same_inside_a_transform(kind, transform):
    metric = _OwnState()
    metric.kind, metric.kept = kind, [1]
    metric.merge_state({"sum_distance": torch.tensor(1.5, dtype=torch.float64), "total": torch.tensor(2)})
    made = []

    def body(value):
        made.append(copy.deepcopy(metric))
        return value.sum()

    _Counted.calls = 0
    (transform(body) if transform else body)(torch.ones(1))
    copied, state = made[0], made[0].got
    assert type(state) is kind
    assert _Counted.calls == 0
    assert kind is not _Linked or state.me is state
    assert (copied.kept is metric.kept) == (kind is _KeepsOne)
    assert copied.total is not metric.total
    assert (copied.sum_distance.item(), copied.total.item()) == (1.5, 2)
    _assert_plain(copied)


class _Slotted(Zimtohrli):
    """Keep one tensor in a slot, so the state is a pair of dicts."""

    __slots__ = ("extra",)

    def __getstate__(self):
        return super().__getstate__(), {"extra": self.extra}

    def __setstate__(self, state):
        super().__setstate__(state[0])
        self.extra = state[1]["extra"]


class _NewDict(Zimtohrli):
    def __reduce_ex__(self, protocol):
        make, args, state, *rest = super().__reduce_ex__(protocol)
        return make, args, dict(state), *rest


_ONE = torch.ones(())
_AROUND = {
    "outside": lambda body: body(_ONE),
    "vmap": lambda body: torch.func.vmap(body)(_ONE[None]),
    **_TRANSFORMS,
    "functionalize": lambda body: torch.func.functionalize(body)(_ONE),
    "grad of functionalize": lambda body: torch.func.grad(torch.func.functionalize(body))(_ONE),
    "functionalize of vmap": lambda body: torch.func.functionalize(torch.func.vmap(body))(_ONE[None]),
}


@pytest.mark.parametrize("copies", ["deepcopy", "clone", "parent-deepcopy"])
@pytest.mark.parametrize("around", _AROUND)
@pytest.mark.parametrize("kind", [_Slotted, _NewDict, _OwnReduce])
def test_a_subclass_with_another_state_gets_the_totals_or_an_error(kind, around, copies):
    metric = kind()
    if kind is _Slotted:
        metric.extra = torch.tensor(7)
    metric.merge_state({"sum_distance": torch.tensor(1.5, dtype=torch.float64), "total": torch.tensor(2)})
    metric.compute()  # The cached mean is a tensor of the state too.
    made = []

    def body(value):
        made.append(_COPIES[copies][0](metric))
        return value * 2

    if "functionalize" in around and kind is not _Slotted:
        with pytest.raises(RuntimeError, match="cannot copy this metric inside torch.func.functionalize"):
            _AROUND[around](body)
        assert made == []
        return
    _AROUND[around](body)
    copied = made[0]
    _assert_plain(copied)
    assert (copied.sum_distance.item(), copied.total.item(), copied.compute().item()) == (1.5, 2, 0.75)
    if kind is _Slotted:
        assert (copied.extra.item(), copied.extra is metric.extra) == (7, False)


@pytest.mark.parametrize("around", _AROUND)
def test_a_metric_unpickled_inside_a_transform_is_free_of_it(around):
    metric = Zimtohrli()
    metric.merge_state({"sum_distance": torch.tensor(1.5, dtype=torch.float64), "total": torch.tensor(2)})
    metric.compute()
    saved = pickle.dumps(metric)
    made = []
    _AROUND[around](lambda value: made.append(pickle.loads(saved)) or value * 2)
    _assert_plain(made[0])
    assert (made[0].sum_distance.item(), made[0].total.item(), made[0].compute().item()) == (1.5, 2, 0.75)


def _reorder(state):
    state["first"] = state.pop("first")


def _replace(state):
    state["first"] = "new"


def _append(state):
    state["appended"] = 1


def _drop_last(state):
    state.popitem()


@pytest.mark.parametrize("edit", [_reorder, _replace, _append, _drop_last])
def test_an_edit_of_the_state_survives_inside_a_transform(edit):
    class Edited(Zimtohrli):
        def __reduce_ex__(self, protocol):
            reduced = super().__reduce_ex__(protocol)
            edit(reduced[2])
            return reduced

    metric = Edited()
    metric.first = "old"
    metric.last = None
    metric.dropped = None
    made = [copy.deepcopy(metric)]
    torch.func.functionalize(lambda value: made.append(copy.deepcopy(metric)) or value)(torch.ones(()))
    outside, inside = made
    assert inside.first == outside.first == ("new" if edit is _replace else "old")
    assert list(inside.__dict__) == list(outside.__dict__)
    order = list(inside.__dict__)
    assert (order.index("first") > order.index("last")) == (edit is _reorder)
    assert ("appended" in order, "dropped" in order) == (edit is _append, edit is not _drop_last)
    assert metric.first == "old"


class _Copies:
    def __copy__(self):
        return "from the mixin"


@pytest.mark.parametrize("inside", [False, True])
def test_other_ways_to_choose_a_shallow_copy_still_work(inside, monkeypatch):
    class Mixed(Zimtohrli, _Copies):
        pass

    class Registered(Zimtohrli):
        pass

    monkeypatch.setitem(copyreg.dispatch_table, Registered, lambda metric: (str, ("registered",)))
    made = []

    def body(value):
        made.extend([copy.copy(Mixed()), copy.copy(Registered())])
        return value

    (torch.func.functionalize(body) if inside else body)(torch.ones(()))
    assert [str(copied) for copied in made] == ["from the mixin", "registered"]  # == on a metric makes a metric.


def test_copying_a_live_state_leaves_the_metric_alone():
    class Live(Zimtohrli):
        def __getstate__(self):
            return self.__dict__

    metric = Live()
    metric.own_state = metric.__dict__
    total = torch.tensor(9)

    def body(value):
        state = metric.__reduce_ex__(4)[2]
        metric.total = total
        metric.added = True
        copied = copy.deepcopy(state)
        assert copied["own_state"] is copied
        return value

    torch.func.functionalize(body)(torch.ones(()))
    assert (metric.total.item(), hasattr(metric, "added")) == (9, True)
