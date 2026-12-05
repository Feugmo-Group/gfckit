"""Tests for the many-particle relaxation model."""
import numpy as np

from gfckit.psd_relaxation import (electrode_Znc, electrode_Znc0, relaxation_curve,
                                   size_classes, sphere_series)
from gfckit.relaxation import fit_relaxation


def test_single_particle_matches_eigen_series():
    t = np.logspace(-1, 4, 50)
    for tau in (10.0, 1000.0):
        R, D, w, rho = size_classes(np.sqrt(tau), 0.0)
        assert np.max(np.abs(relaxation_curve(t, R, D, w, rho) - sphere_series(t, tau))) < 1e-5


def test_Znc0_is_the_small_s_limit():
    R, D, w, rho = size_classes(1.0, 0.5, 1.0, n=15, rct50=0.5, sigma_lnRct=1.0)
    z = electrode_Znc(np.array([1e-9]), R, D, w, rho)[0]
    assert abs(z.real / electrode_Znc0(R, D, w, rho) - 1) < 1e-4


def test_diffusion_floor_near_one_half():
    """However wide the spread of tau_d, diffusion-limited particles stay near alpha = 1/2."""
    T = np.logspace(0, np.log10(7200), 100)
    alphas = []
    for sg in (1.0, 2.0, 3.0):
        R, D, w, rho = size_classes(1.0, 0.0, sg, d0=1e-2, n=25)
        alphas.append(fit_relaxation(T, relaxation_curve(T, R, D, w, rho))["a"])
    assert min(alphas) > 0.44
