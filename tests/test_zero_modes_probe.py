HEADER = """
import torch
import torchzimtohrli
from torchzimtohrli import Zimtohrli, zimtohrli
METRIC_ARGS = {"channel_dim": -2}
def METRIC(**kw): return Zimtohrli(**METRIC_ARGS, **kw)
def SCORE(est, ref): return zimtohrli(est, ref, channel_dim=-2)
def fixture():
    g = torch.Generator().manual_seed(198)
    ref = 0.25 * torch.randn(3, 2, 1300, generator=g).clamp(-3, 3)
    est = 0.8 * ref + 0.05 * torch.randn(3, 2, 1300, generator=g)
    return est, ref
"""
exec(HEADER)
import copy
import io
import json
import pickle
import subprocess
import sys
import tempfile
import threading
import warnings
from contextlib import ExitStack, nullcontext

import torch
from torch.autograd import forward_ad

EST, REF = fixture()
G = torch.Generator().manual_seed(5)
WAY = torch.randn(EST.shape, generator=G, dtype=EST.dtype) * 1e-3
DTYPE = EST.dtype


def grad_of(est=None, ref=None, fwd=nullcontext, bwd=nullcontext, score=None):
    """First derivative by the estimate, with separate contexts around forward and backward."""
    leaf = (EST if est is None else est).detach().clone().requires_grad_()
    with fwd():
        value = (score or SCORE)(leaf, REF if ref is None else ref).sum()
    with bwd():
        (g,) = torch.autograd.grad(value, leaf)
    return g


def hvp_of(fwd=nullcontext, bwd=nullcontext, second=nullcontext):
    leaf = EST.clone().requires_grad_()
    with fwd():
        value = SCORE(leaf, REF).sum()
    with bwd():
        (g,) = torch.autograd.grad(value, leaf, create_graph=True)
    with second():
        (h,) = torch.autograd.grad((g * WAY).sum(), leaf)
    return h


def jvp_of(ctx=nullcontext):
    with ctx(), forward_ad.dual_level():
        out = SCORE(forward_ad.make_dual(EST, WAY), REF).sum()
        t = forward_ad.unpack_dual(out).tangent
        return None if t is None else t.clone()


def func_jvp(ctx=nullcontext):
    with ctx():
        return torch.func.jvp(lambda x: SCORE(x, REF).sum(), (EST,), (WAY,))[1]


def func_grad(ctx=nullcontext):
    with ctx():
        return torch.func.grad(lambda x: SCORE(x, REF).sum())(EST)


def func_hvp(ctx=nullcontext):
    with ctx():
        return torch.func.jvp(torch.func.grad(lambda x: SCORE(x, REF).sum()), (EST,), (WAY,))[1]


class default_dtype:
    def __init__(self, dtype): self.dtype = dtype
    def __enter__(self): self.old = torch.get_default_dtype(); torch.set_default_dtype(self.dtype)
    def __exit__(self, *_): torch.set_default_dtype(self.old)


def nested_enable():
    s = ExitStack(); s.enter_context(torch.no_grad()); s.enter_context(torch.enable_grad()); return s


class deterministic:
    def __enter__(self): torch.use_deterministic_algorithms(True)
    def __exit__(self, *_): torch.use_deterministic_algorithms(False)


MODES = {
    "autocast cpu bfloat16": lambda: torch.autocast("cpu", dtype=torch.bfloat16),
    "autocast cpu float16": lambda: torch.autocast("cpu", dtype=torch.float16),
    "autocast cuda float16 (no GPU)": lambda: torch.autocast("cuda", dtype=torch.float16),
    "default dtype float16": lambda: default_dtype(torch.float16),
    "default dtype bfloat16": lambda: default_dtype(torch.bfloat16),
    "default dtype float32": lambda: default_dtype(torch.float32),
    "default dtype float64": lambda: default_dtype(torch.float64),
    "default device meta": lambda: torch.device("meta"),
    "enable_grad in no_grad": nested_enable,
    "deterministic": deterministic,
}
CASES = {}


def case(name, expect):
    def add(fn):
        CASES[name] = (fn, expect)
        return fn
    return add


for m, ctx in MODES.items():
    CASES[f"{m} | forward"] = (lambda ctx=ctx: grad_of(fwd=ctx), "g")
    CASES[f"{m} | backward"] = (lambda ctx=ctx: grad_of(bwd=ctx), "g")
    CASES[f"{m} | both"] = (lambda ctx=ctx: grad_of(fwd=ctx, bwd=ctx), "g")
    CASES[f"{m} | second order, everywhere"] = (lambda ctx=ctx: hvp_of(ctx, ctx, ctx), "h")
    CASES[f"{m} | forward-mode dual"] = (lambda ctx=ctx: jvp_of(ctx), "j")
    CASES[f"{m} | func.grad"] = (lambda ctx=ctx: func_grad(ctx), "g")
    CASES[f"{m} | func jvp of grad"] = (lambda ctx=ctx: func_hvp(ctx), "h")
for m, ctx in {"no_grad": torch.no_grad, "inference_mode": torch.inference_mode}.items():
    CASES[f"{m} | backward only"] = (lambda ctx=ctx: grad_of(bwd=ctx), "g")
    CASES[f"{m} | second backward only"] = (lambda ctx=ctx: hvp_of(second=ctx), "h")
    CASES[f"{m} | create_graph backward"] = (lambda ctx=ctx: hvp_of(bwd=ctx), "h")
    CASES[f"{m} | forward (must refuse)"] = (lambda ctx=ctx: grad_of(fwd=ctx), "raise")
    CASES[f"{m} | forward-mode dual"] = (lambda ctx=ctx: jvp_of(ctx), "j")
    CASES[f"{m} | func.jvp"] = (lambda ctx=ctx: func_jvp(ctx), "j")
    CASES[f"{m} | func.grad"] = (lambda ctx=ctx: func_grad(ctx), "g")
    CASES[f"{m} | func jvp of grad"] = (lambda ctx=ctx: func_hvp(ctx), "h")

# A smooth plain-PyTorch function shows what PyTorch itself does in the same mode.
def plain(kind, ctx):
    f = lambda x: x.sin().sum()
    with ctx():
        if kind == "dual":
            with forward_ad.dual_level():
                return forward_ad.unpack_dual(f(forward_ad.make_dual(EST, WAY))).tangent is not None
        if kind == "func.jvp":
            return bool(torch.func.jvp(f, (EST,), (WAY,))[1] != 0)
        if kind == "func.grad":
            return bool(torch.func.grad(f)(EST).abs().sum() != 0)
        return bool(torch.func.jvp(torch.func.grad(f), (EST,), (WAY,))[1].abs().sum() != 0)


# Input dtypes and layouts
@case("inference reference", "g")
def _():
    with torch.inference_mode():
        ref = REF.clone()
    return grad_of(ref=ref)


@case("inference reference, second order", "h")
def _():
    with torch.inference_mode():
        ref = REF.clone()
    leaf = EST.clone().requires_grad_()
    (g,) = torch.autograd.grad(SCORE(leaf, ref).sum(), leaf, create_graph=True)
    return torch.autograd.grad((g * WAY).sum(), leaf)[0]


for src in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
    @case(f"{src} leaf cast to the input dtype", "raise-free")
    def _(src=src):
        leaf = EST.to(src).detach().clone().requires_grad_()
        SCORE(leaf.to(DTYPE), REF).sum().backward()
        want = grad_of(est=EST.to(src).to(DTYPE))
        assert leaf.grad.dtype == src, leaf.grad.dtype
        # Compare after the same rounding to the leaf's dtype.
        assert torch.equal(leaf.grad, want.to(src)), (leaf.grad - want.to(src)).abs().max()
        lost = ((leaf.grad == 0) & (want != 0)).sum().item()
        return f"gradient dtype {leaf.grad.dtype}, {lost} of {want.count_nonzero().item()} nonzero entries rounded to 0"


def through(view):
    leaf, back = view()
    SCORE(leaf[1], REF).sum().backward()
    return back(leaf[0].grad)


def strided():
    base = torch.zeros(*EST.shape[:-1], EST.shape[-1] * 3, dtype=DTYPE); base[..., 1::3] = EST
    base.requires_grad_()
    return (base, base[..., 1::3]), lambda g: g[..., 1::3]


def transposed():
    base = EST.movedim(-1, 0).contiguous().clone().requires_grad_()
    return (base, base.movedim(0, -1)), lambda g: g.movedim(0, -1)


def flipped():
    base = EST.flip(-1).clone().requires_grad_()
    return (base, base.flip(-1)), lambda g: g.flip(-1)


def negative():
    base = (-EST).clone().requires_grad_()
    return (base, base._neg_view()), lambda g: -g


def folded():
    base = torch.cat((EST[..., :9], EST), -1).requires_grad_()
    return (base, base[..., 9:]), lambda g: g[..., 9:]


for v in (strided, transposed, flipped, negative, folded):
    CASES[f"view | {v.__name__}"] = (lambda v=v: through(v), "g")


@case("view | expanded estimate", "raise-free")
def _():
    row = EST[0].clone().requires_grad_()
    ref = REF[:1].expand(3, *REF.shape[1:])
    SCORE(row.expand(3, *row.shape), ref).sum().backward()
    want = grad_of(est=EST[:1], ref=REF[:1])[0]
    torch.testing.assert_close(row.grad, 3 * want, rtol=1e-6 if DTYPE == torch.float32 else 1e-12, atol=0 if DTYPE == torch.float64 else 1e-8)
    assert want.abs().max() > 0
    return "three times the single gradient"


@case("view | channels expanded from mono", "raise-free")
def _():
    mono = EST[:, :1].clone().requires_grad_()
    SCORE(mono.expand(EST.shape), REF).sum().backward()
    want = grad_of(est=EST[:, :1].expand(EST.shape)).sum(1, keepdim=True)
    torch.testing.assert_close(mono.grad, want)
    assert want.abs().max() > 0
    return "sum over the channels"


@case("reference alone requires grad", "raise-free")
def _():
    ref = REF.clone().requires_grad_()
    out = SCORE(EST, ref).sum()
    if not out.requires_grad:
        try:
            out.backward()
        except RuntimeError as e:
            return "output has no graph; backward raises: " + str(e)[:60]
    out.backward()
    assert ref.grad.abs().max() > 0
    return f"reference gradient max {ref.grad.abs().max().item():.3g}"


@case("both require grad", "g")
def _():
    leaf, ref = EST.clone().requires_grad_(), REF.clone().requires_grad_()
    SCORE(leaf, ref).sum().backward()
    print("      reference.grad:", None if ref.grad is None else ref.grad.abs().max().item())
    return leaf.grad


@case("func.grad by the reference", "raise-free")
def _():
    g = torch.func.grad(lambda r: SCORE(EST, r).sum())(REF)
    return f"max {g.abs().max().item():.3g}"


@case("nn.Parameter estimate", "g")
def _():
    p = torch.nn.Parameter(EST.clone())
    SCORE(p, REF).sum().backward()
    return p.grad


@case("deepcopied and pickled leaf", "g")
def _():
    leaf = pickle.loads(pickle.dumps(copy.deepcopy(EST.clone().requires_grad_())))
    SCORE(leaf, REF).sum().backward()
    return leaf.grad


@case("backward in another thread that is in inference_mode", "g")
def _():
    leaf = EST.clone().requires_grad_()
    value, out = SCORE(leaf, REF).sum(), []
    def work():
        with torch.inference_mode():
            SCORE(EST, REF)
        value.backward(); out.append(True)
    t = threading.Thread(target=work); t.start(); t.join()
    assert out
    return leaf.grad


# Metric
MODES_M = {"plain": nullcontext, "no_grad": torch.no_grad, "inference_mode": torch.inference_mode,
           "autocast bfloat16": MODES["autocast cpu bfloat16"], "default float16": MODES["default dtype float16"]}
COUNT = len(EST)


def metric_grad(metric, fwd=nullcontext, est=None):
    leaf = (EST if est is None else est).clone().requires_grad_()
    with fwd():
        value = metric(leaf, REF)
    value.backward()
    return leaf.grad * COUNT


for m, ctx in MODES_M.items():
    def made(ctx=ctx):
        with ctx():
            metric = METRIC()
        return metric_grad(metric)
    CASES[f"metric | constructed under {m}"] = (made, "m")
    def warmed(ctx=ctx):
        metric = METRIC()
        with ctx():
            metric(EST, REF); metric.update(EST, REF); metric.compute()
        return metric_grad(metric)
    CASES[f"metric | first forward, update and compute under {m}"] = (warmed, "m")
    def moved(ctx=ctx):
        metric = METRIC()
        with ctx():
            metric.to("cpu").half()
        return metric_grad(metric)
    CASES[f"metric | .to().half() under {m}"] = (moved, "m")
    def reset(ctx=ctx):
        metric = METRIC(); metric.update(EST, REF)
        with ctx():
            metric.reset()
        return metric_grad(metric)
    CASES[f"metric | reset under {m}"] = (reset, "m")
CASES["metric | called inside autocast"] = (lambda: metric_grad(METRIC(), MODES["autocast cpu bfloat16"]), "m")
CASES["metric | called inside default float16"] = (lambda: metric_grad(METRIC(), MODES["default dtype float16"]), "m")
CASES["metric | called inside default device meta"] = (lambda: metric_grad(METRIC(), MODES["default device meta"]), "m")
CASES["metric | called inside no_grad"] = (lambda: metric_grad(METRIC(), torch.no_grad), "m-or-raise")
CASES["metric | called inside inference_mode"] = (lambda: metric_grad(METRIC(), torch.inference_mode), "m-or-raise")
for cast in ("half", "bfloat16", "float", "double"):
    CASES[f"metric | parent .{cast}()"] = (lambda cast=cast: metric_grad(getattr(torch.nn.ModuleList([METRIC()]), cast)()[0]), "m")


@case("metric | deepcopy, pickle, torch.save after a graph-holding forward", "m")
def _():
    metric = METRIC()
    leaf = EST.clone().requires_grad_()
    held = metric(leaf, REF)
    a = metric_grad(copy.deepcopy(metric))
    b = metric_grad(pickle.loads(pickle.dumps(metric)))
    buf = io.BytesIO(); torch.save(metric, buf); buf.seek(0)
    c = metric_grad(torch.load(buf, weights_only=False))
    held.backward()
    assert torch.equal(a, b) and torch.equal(a, c) and torch.equal(a, leaf.grad * COUNT)
    return a


@case("metric | update then compute", "raise-free")
def _():
    metric = METRIC(); leaf = EST.clone().requires_grad_()
    metric.update(leaf, REF)
    try:
        metric.compute().backward()
    except RuntimeError as e:
        return "compute() has no graph; backward raises: " + str(e)[:60]
    raise AssertionError("compute().backward() ran")


@case("metric | compute after forward", "raise-free")
def _():
    metric = METRIC(); leaf = EST.clone().requires_grad_()
    metric(leaf, REF)
    assert not metric.compute().requires_grad
    return "detached"


@case("metric | MetricCollection", "m")
def _():
    from torchmetrics import MetricCollection
    col = MetricCollection({"a": METRIC(), "b": METRIC()})
    col.update(EST, REF); col.compute()  # forms compute groups
    leaf = EST.clone().requires_grad_()
    out = col(leaf, REF)
    (out["a"] + out["b"]).backward()
    return leaf.grad * COUNT / 2


@case("metric | compositional 100 - metric", "m")
def _():
    leaf = EST.clone().requires_grad_()
    (100 - METRIC())(leaf, REF).backward()
    return -leaf.grad * COUNT


@case("metric | compute_on_cpu and full_state_update", "m")
def _():
    class Full(type(METRIC())):
        full_state_update = True
    a = metric_grad(METRIC(compute_on_cpu=True))
    b = metric_grad(Full(**METRIC_ARGS))
    torch.testing.assert_close(a, b)
    return a


# A model trained in each precision setup, against finite steps of the same loss.
class Gain(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gain = torch.nn.Parameter(torch.tensor(0.75, dtype=torch.float32))
        self.metric = METRIC()
    def forward(self, x, y):
        return self.metric(((x.float() * self.gain).to(DTYPE)).clamp(-1, 1), y)


def gain_grad(model, ctx=nullcontext, bctx=nullcontext):
    with ctx():
        loss = model(REF, REF)
    with bctx():
        loss.backward()
    core = getattr(model, "module", model)
    return core.gain.grad.clone()


for m, ctx in {**MODES}.items():
    CASES[f"model | {m}"] = (lambda ctx=ctx: gain_grad(Gain(), ctx, ctx), "p")
CASES["model | deepcopy"] = (lambda: gain_grad(copy.deepcopy(Gain())), "p")
CASES["model | pickle"] = (lambda: gain_grad(pickle.loads(pickle.dumps(Gain()))), "p")
CASES["model | half then float"] = (lambda: gain_grad(Gain().half().float()), "p")


@case("model | half parameters, input cast by the caller", "p")
def _():
    return gain_grad(Gain().half()).float()


@case("model | GradScaler on CPU", "p")
def _():
    model, scaler = Gain(), torch.amp.GradScaler("cpu", init_scale=1024.0)
    opt = torch.optim.SGD(model.parameters(), lr=1.0)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = model(REF, REF)
    scaler.scale(loss).backward(); scaler.unscale_(opt)
    return model.gain.grad.clone()


@case("model | functional_call under func.grad", "p")
def _():
    model = Gain()
    def loss(gain):
        return SCORE((REF.float() * gain).to(DTYPE).clamp(-1, 1), REF).mean()
    return torch.func.grad(loss)(model.gain.detach())


@case("model | DDP, one Gloo rank, three steps, dist_sync_on_step off and on", "p")
def _():
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    with tempfile.NamedTemporaryFile() as f:
        dist.init_process_group("gloo", init_method=f"file://{f.name}", rank=0, world_size=1)
        try:
            got = []
            for on_step in (False, True):
                for static in (False, True):
                    core = Gain(); core.metric = METRIC(dist_sync_on_step=on_step)
                    model = DDP(core, static_graph=static)
                    for _ in range(3):
                        core.gain.grad = None
                        got.append(gain_grad(model))
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        core.metric.compute()
        finally:
            dist.destroy_process_group()
    assert all(torch.equal(x, got[0]) for x in got), got
    return got[0]


FIRST = {
    "no_grad": "torch.no_grad()", "inference_mode": "torch.inference_mode()",
    "autocast bfloat16": "torch.autocast('cpu', dtype=torch.bfloat16)",
    "autocast float16": "torch.autocast('cpu', dtype=torch.float16)",
    "default device meta": "torch.device('meta')", "plain": "nullcontext()",
    "func.grad": "FUNC", "func.jvp": "JVP", "dual level": "DUAL",
    "default float16": "HALF", "metric under inference_mode": "METRICINF",
}
CODE = """
import hashlib, sys, torch
from contextlib import nullcontext
from torch.autograd import forward_ad
EST, REF = fixture()
how = sys.argv[1]
if how == "FUNC": torch.func.grad(lambda x: SCORE(x, REF).sum())(EST)
elif how == "JVP": torch.func.jvp(lambda x: SCORE(x, REF).sum(), (EST,), (EST,))
elif how == "DUAL":
    with forward_ad.dual_level(): SCORE(forward_ad.make_dual(EST, EST), REF)
elif how == "HALF":
    torch.set_default_dtype(torch.float16); SCORE(EST, REF); torch.set_default_dtype(torch.float32)
elif how == "METRICINF":
    with torch.inference_mode(): m = METRIC(); m(EST, REF)
    leaf = EST.clone().requires_grad_(); m(leaf, REF).backward(); assert leaf.grad.abs().max() > 0
else:
    with eval(how): SCORE(EST, REF)
leaf = EST.clone().requires_grad_()
(g,) = torch.autograd.grad(SCORE(leaf, REF).sum(), leaf, create_graph=True)
(h,) = torch.autograd.grad(g.square().sum(), leaf)
t = torch.func.jvp(lambda x: SCORE(x, REF).sum(), (EST,), (EST,))[1]
assert g.abs().max() > 0 and h.abs().max() > 0 and t != 0
print(g.dtype, *(hashlib.sha256(repr(x.tolist()).encode()).hexdigest()[:16] for x in (g.detach(), h, t)))
"""


def fresh(how):
    run = subprocess.run([sys.executable, "-I", "-W", "ignore", "-c", HEADER + CODE, how],
                         capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stderr[-1200:]
    return run.stdout.strip()


def describe(got, want):
    if got is None:
        return "NONE (no derivative)", False
    if got.dtype != want.dtype:
        return f"dtype {got.dtype}, wanted {want.dtype}", False
    if not got.count_nonzero():
        return "ALL ZERO", False
    rel = ((got - want).abs().max() / want.abs().max()).item()
    text = "bitwise equal" if torch.equal(got, want) else f"relative difference {rel:.2e}"
    return text, rel < (3e-4 if want.dtype == torch.float32 else 1e-9)


def run_all():
    warnings.simplefilter("ignore")
    base = {"g": grad_of(), "h": hvp_of(), "j": jvp_of(), "m": metric_grad(METRIC()), "p": gain_grad(Gain())}
    for k, v in base.items():
        assert v.count_nonzero(), k
        print(f"BASE {k} {tuple(v.shape)} {v.dtype} max {v.abs().max().item():.4g}, "
              f"{v.count_nonzero().item()}/{v.numel()} nonzero")
    # Finite difference of the score along WAY anchors the baseline.
    for eps in (1e-2, 1e-1, 1.0):
        up, dn = (SCORE((EST.double() + s * eps * WAY.double()).to(DTYPE), REF).double().sum() for s in (1, -1))
        print(f"BASE finite difference eps {eps}: {((up - dn) / (2 * eps)).item():.6g}  directional "
              f"{(base['g'].double() * WAY.double()).sum().item():.6g}  jvp {base['j'].item():.6g}")
    bad = []
    for name, (fn, expect) in CASES.items():
        try:
            got = fn()
        except Exception as error:
            text = f"raises {type(error).__name__}: {str(error).splitlines()[0][:110]}"
            ok = expect in ("raise", "m-or-raise")
        else:
            if expect == "raise-free":
                text, ok = got, True
            elif expect == "raise":
                text, ok = "did not raise", False
            else:
                text, ok = describe(got, base[expect[0]])
        print(("ok   " if ok else "BAD  ") + name + " -> " + text, flush=True)
        if not ok:
            bad.append(name)
    for m, ctx in {**MODES, "no_grad": torch.no_grad, "inference_mode": torch.inference_mode}.items():
        for kind in ("dual", "func.jvp", "func.grad", "func hvp"):
            try:
                r = plain(kind, ctx)
            except Exception as error:
                r = f"raises {type(error).__name__}: {str(error)[:60]}"
            if r is not True:
                print(f"CONTROL plain torch sin | {m} | {kind} -> derivative kept: {r}")
    want = fresh("nullcontext()")
    print("FRESH baseline", want)
    for name, how in FIRST.items():
        try:
            got = fresh(how)
        except AssertionError as error:
            got = "FAILED " + str(error)[-300:]
        print(("ok   " if got == want else "BAD  ") + f"fresh process, first call under {name} -> {got}", flush=True)
        if got != want:
            bad.append("fresh " + name)
    print("TOTAL", len(CASES) + len(FIRST), "BAD", bad)
    return bad


def test_probe():
    assert run_all() == []
