"""Open-circuit relaxation of an electrode made of many spherical particles (numpy).

Why real graphite relaxes with a fractional exponent alpha well below 1/2.

Each particle of radius R and solid diffusivity D stores lithium through the
spherical diffusion impedance (per unit surface area)

    Z_p(s) = K tanh(q) / (q - tanh(q)),   q = sqrt(s tau_d),  tau_d = R^2 / D,
    K = |dU/dc| R / (F D).

At low frequency Z_p -> K (3/q^2 + 1/5): a capacitor (the stored charge) in
series with the diffusion resistance K/5.  All particles sit at the same
electrode potential, so they are in parallel, weighted by surface area:

    1/Z_el(s) = sum_k A_k / Z_p,k(s),     A_k proportional to w_k / R_k,

with w_k the volume fraction of class k.  The capacitive part 1/(s C) with
C = sum_k A_k R_k / (3 |dU/dc|/F) is the charge that stays in the electrode; the
rest, Z_nc = Z_el - 1/(sC), is what relaxes when the current stops:

    V(t) - V_inf = I L^{-1}[ (Z_nc(0) - Z_nc(s)) / s ](t).

One particle gives sum_n (2 K / lambda_n^2) exp(-lambda_n^2 t / tau_d), tan
lambda_n = lambda_n: a narrow spread of time constants, alpha near 0.5-0.8 over
a 1-7200 s window.  A spread of tau_d = R^2/D across particles widens it.  Radii
come from the measured PSD (lognormal through D10, D50, D90); D may also vary
from particle to particle (graphite is strongly anisotropic), lognormal with
width sigma_lnD.  The total spread of ln tau_d is then
sqrt((2 sigma_lnR)^2 + sigma_lnD^2).

Interfacial resistance.  A resistive film or slow charge transfer on each
particle adds R_ct in series: Z_p = R_ct + K shape(q).  Written as rho = R_ct/K,
the particle behaves as a diffusion element when rho << 1/5 and as a resistor
charging a capacitor (one exponential, time constant ~ R_ct C_p) when rho >> 1/5.
Only in that second regime can a spread of particles push alpha below 1/2; pure
diffusion keeps the short-time sqrt(t) of every particle and alpha stays >= ~0.47.

Not included: electrolyte transport in the pores (tau ~ L^2/D_e,eff, a few
hundred seconds for these electrodes), the non-linearity of the OCV, and
charge-transfer relaxation (milliseconds, outside the window).
"""
import numpy as np
from scipy.optimize import brentq

from .relaxation import _talbot_nodes

_Z90 = 1.2815515655446004          # standard-normal 90th percentile


def lognormal_from_percentiles(d10, d50, d90):
    """(median, sigma_ln) of a volume-weighted lognormal through D10, D50, D90."""
    return d50, np.log(d90 / d10) / (2.0 * _Z90)


def size_classes(r50, sigma_lnR, sigma_lnD=0.0, d0=1.0, n=41, span=4.0,
                 rct50=0.0, sigma_lnRct=0.0):
    """Particle classes on a (ln R, ln D, ln R_ct) grid.

    Returns R, D, w (volume weights) and rho = R_ct / K per class, where R_ct is
    lognormal with median rct50 in units of K50 = r50/d0 (the diffusion scale of
    the median particle).  With rct50 = 0 there is no interfacial resistance.
    """
    ax = lambda sg: np.linspace(-span, span, n) if sg > 0 else np.zeros(1)
    ZR, ZD, ZC = np.meshgrid(ax(sigma_lnR), ax(sigma_lnD), ax(sigma_lnRct), indexing="ij")
    w = np.exp(-0.5 * (ZR ** 2 + ZD ** 2 + ZC ** 2))
    w /= w.sum()
    R = r50 * np.exp(sigma_lnR * ZR)
    D = d0 * np.exp(sigma_lnD * ZD)
    rct = rct50 * (r50 / d0) * np.exp(sigma_lnRct * ZC)
    rho = rct / (R / D)
    return R.ravel(), D.ravel(), w.ravel(), rho.ravel()


def _sphere_shape(q):
    """shape(q) = tanh(q) / (q - tanh(q)) and h(q) = (q^2 shape - 3) / q^2.

    shape -> 3/q^2 + 1/5 - q^2/175 and h -> 1/5 - q^2/175 as q -> 0; the series
    is used there so neither is formed by cancellation.
    """
    q = np.asarray(q, dtype=complex)
    shape = np.empty_like(q)
    h = np.empty_like(q)
    small = np.abs(q) < 1e-2
    qs = q[small]
    shape[small] = 3.0 / qs ** 2 + 0.2 - qs ** 2 / 175.0
    h[small] = 0.2 - qs ** 2 / 175.0
    ql = q[~small]
    t = np.tanh(ql)
    shape[~small] = t / (ql - t)
    h[~small] = (ql ** 2 * shape[~small] - 3.0) / ql ** 2
    return shape, h


def electrode_Znc(s, R, D, w, rho=0.0):
    """Non-capacitive electrode impedance Z_nc(s), in units of |dU/dc|/F = 1.

    With c_k = A_k tau_k / (3 K_k) (so C = sum c_k), rho_k = R_ct,k / K_k and
    g_k = 3 / (q_k^2 (shape_k + rho_k)):
        Y = s sum c_k g_k,   Z_nc = 1/Y - 1/(sC) = sum c_k (1-g_k)/s / (sum c_k g_k * C),
    and (1-g)/s = tau (h + rho) / (q^2 (shape + rho)): no cancellation at small s.
    """
    s = np.asarray(s, dtype=complex)
    A, K, tau = w / R, R / D, R ** 2 / D
    c = A * tau / (3.0 * K)
    q2 = s[..., None] * tau
    shape, h = _sphere_shape(np.sqrt(q2))
    rho = np.broadcast_to(np.asarray(rho, dtype=float), tau.shape)
    g = 3.0 / (q2 * (shape + rho))
    one_minus_g_over_s = tau * (h + rho) / (q2 * (shape + rho))
    return np.sum(c * one_minus_g_over_s, axis=-1) / (np.sum(c * g, axis=-1) * np.sum(c))


def electrode_Znc0(R, D, w, rho=0.0):
    """Z_nc(0) = sum c tau (1/5 + rho)/3 / C^2, the s -> 0 limit of electrode_Znc."""
    A, K, tau = w / R, R / D, R ** 2 / D
    c = A * tau / (3.0 * K)
    return np.sum(c * tau * (0.2 + np.asarray(rho)) / 3.0) / np.sum(c) ** 2


def relaxation_curve(t, R, D, w, rho=0.0, M=32):
    """Normalised V(t) - V_inf after a long constant current, r(0+) = 1."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    z0 = electrode_Znc0(R, D, w, rho)
    d, g = _talbot_nodes(M)
    s = d[None, :] / t[:, None]
    F = (z0 - electrode_Znc(s, R, D, w, rho)) / s
    r = (2.0 / (5.0 * t)) * np.real(F @ g)
    return r / z0


def sphere_series(t, tau_d, n_terms=200):
    """Single-particle reference: 5 sum 2/lambda_n^2 exp(-lambda_n^2 t/tau_d)."""
    lam = np.array([brentq(lambda x: np.tan(x) - x, (k + 0.5) * np.pi - 1.5,
                           (k + 0.5) * np.pi - 1e-9) for k in range(1, n_terms + 1)])
    t = np.atleast_1d(np.asarray(t, dtype=float))
    return 5.0 * np.sum(2.0 / lam ** 2 * np.exp(-np.outer(t / tau_d, lam ** 2)), axis=1)
