"""Correctness tests for the forward operator against analytic identities."""
import jax
import jax.numpy as jnp
import pytest

from gfckit.operators import caputo_L1, gamma

jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("alpha", [0.3, 0.5, 0.7, 1.0])
def test_caputo_of_powerlaw_is_constant(alpha):
    """^C D^a [t^a] should equal Gamma(a+1) on the interior."""
    N = 4000
    t = jnp.linspace(0.0, 5.0, N)
    ds = float(t[1] - t[0])
    d = caputo_L1(t ** alpha, ds, alpha)
    est = float(jnp.median(d[N // 4:]))
    assert abs(est - float(gamma(alpha + 1.0))) < 1e-3


def test_fickian_limit():
    """alpha=1 reduces to the ordinary derivative: ^C D^1 [t] = 1."""
    N = 2000
    t = jnp.linspace(0.0, 5.0, N)
    ds = float(t[1] - t[0])
    d = caputo_L1(t, ds, 1.0)
    assert abs(float(jnp.median(d[N // 4:])) - 1.0) < 1e-6


@pytest.mark.parametrize("alpha", [0.3, 0.5, 0.7])
def test_caputo_L1_refinement_order(alpha):
    """For u = t^2 the L1 error on the interior falls at about the order 2 - alpha."""
    def med_err(N):
        t = jnp.linspace(0.0, 5.0, N)
        d = caputo_L1(t ** 2, float(t[1] - t[0]), alpha)
        ex = gamma(3.0) / gamma(3.0 - alpha) * t ** (2.0 - alpha)
        return float(jnp.median((jnp.abs(d - ex) / ex)[N // 4:]))

    e1, e2 = med_err(1000), med_err(2000)
    assert jnp.log2(e1 / e2) > 2.0 - alpha - 0.1


@pytest.mark.parametrize("alpha", [0.3, 0.5, 0.7])
def test_caputo_L1_exact_for_linear(alpha):
    """A linear function is reproduced to rounding: ^C D^a [t] = t^(1-a)/Gamma(2-a)."""
    N = 1000
    t = jnp.linspace(0.0, 5.0, N)
    d = caputo_L1(t, float(t[1] - t[0]), alpha)
    ex = t ** (1.0 - alpha) / gamma(2.0 - alpha)
    assert float(jnp.max(jnp.abs(d - ex)[1:] / ex[1:])) < 1e-10
