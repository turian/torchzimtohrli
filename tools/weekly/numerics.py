"""Compare a fixed corpus and a fresh reproducible sample on the installed wheel."""
from fractions import Fraction
import os
from importlib.metadata import version

from beartype import beartype
from hypothesis import given, seed, settings, strategies as st
from jaxtyping import Float64, TypeCheckError, jaxtyped
import mpmath as mp
import torch

from torchzimtohrli._nsim import _sqrt_f32, _trailing_sum


@jaxtyped(typechecker=beartype)
def same_shape(source: Float64[torch.Tensor, "n"], result: Float64[torch.Tensor, "n"]):
    return result


def controls():
    values = torch.ones(3, dtype=torch.float64)
    same_shape(values, values)
    for incorrect in (values.float(), values[:2]):
        try:
            same_shape(values, incorrect)
        except TypeCheckError:
            continue
        raise AssertionError("Output guard accepted the planted mistake")

    x = torch.tensor([2.0**40, 1., 1.], dtype=torch.float32, requires_grad=True)
    last = _trailing_sum(x, 2, 0)[-1]
    # Preserve the reference prefix rounding even where the direct sum differs.
    if last.item() != 0 or last.item() == x[-2:].sum().item():
        raise AssertionError("Lost the cancellation witness")
    torch.testing.assert_close(torch.autograd.grad(last, x)[0], x.new_tensor([0., 1., 1.]))


cases = st.tuples(st.integers(1, (1 << 24) - 1), st.integers(-140, 100), st.integers(0, 10),
                  st.integers(0, 7))


def check(case, sqrt=_sqrt_f32, trailing_sum=_trailing_sum):
    n, exponent, width, index = case
    word = torch.tensor([n * 2.0**exponent], dtype=torch.float32)
    # Every input is exactly representable with 24 significant bits. Round
    # the oracle to binary32 precision before converting the result to float.
    with mp.workprec(24):
        expected_root = torch.tensor([float(mp.sqrt(float(word[0])))], dtype=torch.float32)
    torch.testing.assert_close(sqrt(word), expected_root, atol=0, rtol=0, msg="root")

    # Torch can use other code for whole vectors, so take lengths on both sides of 8 and 16.
    length = (1, 7, 8, 9, 15, 16, 17, 33)[index]
    words = [((n + 40503 * j) % ((1 << 24) - 1) + 1) * 2.0**exponent for j in range(length)]
    with mp.workprec(24):
        roots = [float(mp.sqrt(value)) for value in words]
    torch.testing.assert_close(sqrt(torch.tensor(words, dtype=torch.float32)),
                               torch.tensor(roots, dtype=torch.float32), atol=0, rtol=0, msg="vector root")

    # Dyadic values keep the oracle exact in both summation orders.
    values = [Fraction((n * (j + 1)) % 257 - 128, 256) for j in range(8)]
    x = torch.tensor(list(map(float, values)), dtype=torch.float64, requires_grad=True)
    result = same_shape(x, trailing_sum(x, width, 0))
    reference = [float(sum(values[max(0, j + 1 - width):j + 1])) for j in range(8)]
    torch.testing.assert_close(result, x.new_tensor(reference), atol=0, rtol=0, msg="sum")
    gradient = torch.autograd.grad(result[index], x)[0]
    mask = [float(index - width < j <= index) for j in range(8)]
    torch.testing.assert_close(gradient, x.new_tensor(mask), atol=0, rtol=0, msg="gradient window")


def planted_mistakes():
    """Require the oracle to reject each mistake on a case the real functions pass."""
    def next_root(values):
        root = _sqrt_f32(values)
        return torch.nextafter(root, torch.full_like(root, torch.inf))

    def long_root(values):
        return next_root(values) if values.numel() >= 8 else _sqrt_f32(values)

    def wide_gradient(values, width, dim):
        wrong = _trailing_sum(values, width + 1, dim)
        return _trailing_sum(values, width, dim).detach() + wrong - wrong.detach()

    def shifted_sum(values, width, dim):
        # The gradient stays correct.
        return _trailing_sum(values, width, dim) + 2**-8

    case = (3, 0, 2, 5)
    check(case)
    # Each mistake must fail the check that targets it.
    for target, mistake in (("root", {"sqrt": next_root}), ("vector root", {"sqrt": long_root}),
                            ("sum", {"trailing_sum": shifted_sum}),
                            ("gradient window", {"trailing_sum": wide_gradient})):
        try:
            check(case, **mistake)
        except AssertionError as error:
            if str(error) == target:
                continue
            raise RuntimeError(f"The planted {target} mistake failed another check: {error}") from None
        raise RuntimeError(f"The oracle accepted the planted {target} mistake")
    print("Caught the planted root, vector root, sum and gradient window mistakes")


def run(number):
    seen = set()

    @seed(number)
    @settings(max_examples=256, database=None, deadline=None)
    @given(cases)
    def exercise(case):
        check(case)
        seen.add(case)

    exercise()
    if len(seen) < 240:
        raise AssertionError("Too few different examples")
    print("Seed", number, "distinct inputs", len(seen))
    return seen


if __name__ == "__main__":
    torch.set_num_threads(1)
    mp.mp.dps = 80
    print({name: version(name) for name in ("torch", "hypothesis", "mpmath", "jaxtyping", "beartype")})
    controls()
    planted_mistakes()
    baseline = run(20261220)
    fresh = run(int(os.environ["GITHUB_RUN_ID"]))
    print("Additional inputs", len(fresh - baseline))
    if not fresh - baseline:
        raise AssertionError("Rotating seed added no cases")
