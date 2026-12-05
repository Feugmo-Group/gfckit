"""Tests for the Mittag-Leffler relaxation used in place of EIS."""
import numpy as np
from scipy.special import erfcx, gamma

from gfckit.relaxation import (compare_models, fit_relaxation, log_subsample,
                               ml_relaxation, plating_marker)


def test_ml_closed_forms():
    """alpha=1 is exp(-x); alpha=1/2 is exp(x) erfc(sqrt(x))."""
    x = np.logspace(-4, 4, 60)
    assert np.max(np.abs(ml_relaxation(x, 1.0) - np.exp(-x))) < 1e-9
    assert np.max(np.abs(ml_relaxation(x, 0.5) - erfcx(np.sqrt(x)))) < 1e-9


def test_ml_matches_power_series():
    """E_a(-z) = sum_k (-z)^k / Gamma(1 + a k), convergent and exact for z < 1."""
    x = np.logspace(-6, -0.5, 20)
    for a in (0.2, 0.45, 0.8):
        z = x ** a
        series = sum((-z) ** k / gamma(1 + a * k) for k in range(80))
        assert np.max(np.abs(ml_relaxation(x, a) - series)) < 1e-8


def test_fit_recovers_alpha_tau_from_noisy_rest():
    """A 2 h, 1 s rest with 0.3 mV noise, as a cycler logs a rest."""
    rng = np.random.default_rng(1)
    t = np.arange(1.0, 7201.0)
    for a, tau in [(0.35, 50.0), (0.6, 300.0), (0.8, 3000.0)]:
        v = 100.0 + 400.0 * ml_relaxation(t / tau, a) + rng.normal(0, 0.3, t.size)
        f = fit_relaxation(*log_subsample(t, v))
        assert abs(f["a"] - a) < 0.02
        assert abs(np.log(f["tau"] / tau)) < 0.1
        assert f["tau_in_window"]


def test_aic_prefers_ml_over_exponential_on_ml_data():
    rng = np.random.default_rng(2)
    t = np.arange(1.0, 7201.0)
    v = 1000.0 + 300.0 * ml_relaxation(t / 200.0, 0.5) + rng.normal(0, 0.3, t.size)
    fits = compare_models(*log_subsample(t, v))
    assert fits["ml"]["delta_aic"] == 0.0
    assert fits["exp"]["delta_aic"] > 100.0


def test_plating_marker_finds_final_step():
    """Log-linear rise, a plateau, then a sigmoid jump centred at 600 s."""
    t = np.logspace(0, np.log10(7200), 300)
    v = np.minimum(10 * np.log(t), 60) + 40 / (1 + np.exp(-8 * np.log(t / 600)))
    t_step, before, after = plating_marker(t, v)
    assert abs(np.log(t_step / 600)) < 0.15
    assert after - before > 30


def test_plating_marker_resolves_small_shifts():
    """A 3% shift of the step must move t_step by ~3%, not by a whole grid cell."""
    t = np.arange(1.0, 7201.0)
    out = []
    for c in (100.0, 103.0):
        v = np.minimum(10 * np.log(t), 45) + 40 / (1 + np.exp(-8 * np.log(t / c)))
        out.append(plating_marker(t, v, t_min=3.0)[0])
    assert abs(out[1] / out[0] - 1.03) < 0.005
