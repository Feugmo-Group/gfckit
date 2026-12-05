"""Open-circuit relaxation as a time-domain substitute for EIS (numpy/scipy).

A constant-phase element Z = 1/(Q (jw)^alpha) in parallel with a resistance R is
the fractional element that EIS fits.  Interrupt a current through it and the
voltage across the branch relaxes as a Mittag-Leffler function,

    V(t) = V_inf + dV * E_alpha( -(t/tau)^alpha ),     tau^alpha = R Q,

with the SAME alpha as the impedance exponent.  alpha = 1 is the ordinary RC
exponential.  So a cycler that logs the rest after a current step at ~1 s
already measures the fractional order that an impedance analyser would, and
costs nothing extra: every protocol has rests.

E_alpha(-x^alpha) is evaluated as the fixed-Talbot inverse of its transform
s^(alpha-1) / (s^alpha + 1), the same contour as `laplace.talbot_inverse` but
vectorised over t so a 7200-point rest fits in milliseconds.

Fitting uses variable projection: for fixed (alpha, tau) the model is linear in
(V_inf, dV), so those two are solved exactly and the optimiser only searches the
two nonlinear parameters.  A coarse grid seeds it, which matters because a slow
relaxation seen over a finite window has a long flat valley in (alpha, tau).

The loader reads Neware cycler exports (Info / Cycle / Statis / Detail sheets);
pandas and openpyxl are imported only when it is called.
"""
import numpy as np
from scipy.optimize import least_squares


# --------------------------------------------------------------------------
# Mittag-Leffler relaxation
# --------------------------------------------------------------------------

def _talbot_nodes(M):
    k = np.arange(1, M)
    th = k * np.pi / M
    ctn = 1.0 / np.tan(th)
    d = np.concatenate([[2.0 * M / 5.0],
                        (2.0 * k * np.pi / 5.0) * ctn + 1j * (2.0 * k * np.pi / 5.0)])
    g = np.concatenate([[0.5 * np.exp(2.0 * M / 5.0)],
                        (1.0 + 1j * th * (1.0 + ctn ** 2) - 1j * ctn)
                        * np.exp(d[1:])])
    return d, g


def ml_relaxation(x, alpha, M=32):
    """E_alpha(-x^alpha) for x >= 0 (x = t/tau), vectorised over x.

    alpha = 1 gives exp(-x); alpha = 1/2 gives exp(x) erfc(sqrt(x)).
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    out = np.ones_like(x)
    pos = x > 0
    if not pos.any():
        return out
    d, g = _talbot_nodes(M)
    s = d[None, :] / x[pos, None]
    F = s ** (alpha - 1.0) / (s ** alpha + 1.0)
    out[pos] = (2.0 / (5.0 * x[pos])) * np.real(F @ g)
    return np.clip(out, 0.0, 1.0)


def stretched_exponential(x, beta):
    """Kohlrausch-Williams-Watts exp(-x^beta): the usual empirical competitor."""
    return np.exp(-np.power(np.asarray(x, dtype=float), beta))


_SHAPES = {"ml": ml_relaxation, "kww": stretched_exponential}


# --------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------

def log_subsample(t, v, n=160, t_min=1.0):
    """Keep ~n points evenly spaced in log t.

    A 1 s logger puts 90% of its samples in the last decade, so an unweighted
    fit to the raw record is a fit to the tail.  Log spacing gives each decade
    equal say, which is what a multi-decade relaxation needs.
    """
    t = np.asarray(t, dtype=float)
    v = np.asarray(v, dtype=float)
    keep = t >= t_min
    t, v = t[keep], v[keep]
    grid = np.logspace(np.log10(t[0]), np.log10(t[-1]), n)
    idx = np.unique(np.searchsorted(t, grid).clip(0, len(t) - 1))
    return t[idx], v[idx]


def _project(shape, t, v, a, log_tau):
    """Best (V_inf, dV) for fixed shape parameters; returns (coef, residual)."""
    phi = _SHAPES[shape](t / np.exp(log_tau), a)
    A = np.stack([np.ones_like(t), phi], axis=1)
    coef, *_ = np.linalg.lstsq(A, v, rcond=None)
    return coef, A @ coef - v


def fit_relaxation(t, v, shape="ml", a_bounds=(0.05, 1.0),
                   log_tau_bounds=None):
    """Fit V(t) = V_inf + dV * shape(t/tau; a) by variable projection.

    shape "ml" is the Mittag-Leffler (CPE) relaxation, a = alpha; shape "kww"
    is the stretched exponential, a = beta.  Fixing a_bounds=(1, 1) gives the
    plain exponential.

    Returns a dict with a, tau, V_inf, dV, rmse, aic, n, se_a, se_log_tau and
    tau_in_window (False when tau lies outside the sampled range: then only one
    asymptotic branch was seen and only dV tau^(-+alpha), not tau, is identified).
    """
    t = np.asarray(t, dtype=float)
    v = np.asarray(v, dtype=float)
    if log_tau_bounds is None:
        log_tau_bounds = (np.log(t[0]) - 2.0, np.log(t[-1]) + 6.0)
    lo = np.array([a_bounds[0], log_tau_bounds[0]])
    hi = np.array([a_bounds[1], log_tau_bounds[1]])
    fixed_a = a_bounds[0] == a_bounds[1]

    # coarse grid seed
    a_grid = [a_bounds[0]] if fixed_a else np.linspace(lo[0], hi[0], 12)
    lt_grid = np.linspace(lo[1], hi[1], 25)
    best = min(((np.sum(_project(shape, t, v, a, lt)[1] ** 2), a, lt)
                for a in a_grid for lt in lt_grid))
    _, a0, lt0 = best

    if fixed_a:
        res = least_squares(lambda p: _project(shape, t, v, a0, p[0])[1],
                            [lt0], bounds=([lo[1]], [hi[1]]))
        a_hat, lt_hat = a0, res.x[0]
    else:
        eps = 1e-9
        res = least_squares(lambda p: _project(shape, t, v, p[0], p[1])[1],
                            [np.clip(a0, lo[0] + eps, hi[0] - eps), lt0],
                            bounds=(lo, hi))
        a_hat, lt_hat = res.x
    coef, r = _project(shape, t, v, a_hat, lt_hat)

    n = len(t)
    k = 3 if fixed_a else 4
    rss = float(np.sum(r ** 2))
    se_a, se_lt = _standard_errors(shape, t, v, a_hat, lt_hat, coef, rss, n, k,
                                   fixed_a)
    return dict(shape=shape, a=float(a_hat), tau=float(np.exp(lt_hat)),
                V_inf=float(coef[0]), dV=float(coef[1]),
                rmse=float(np.sqrt(rss / n)),
                aic=float(n * np.log(max(rss, 1e-300) / n) + 2 * k), n=n,
                se_a=se_a, se_log_tau=se_lt,
                tau_in_window=bool(t[0] <= np.exp(lt_hat) <= t[-1]))


def _standard_errors(shape, t, v, a, lt, coef, rss, n, k, fixed_a):
    """Gauss-Newton standard errors from the full 4-parameter Jacobian."""
    def model(p):
        return p[0] + p[1] * _SHAPES[shape](t / np.exp(p[3]), p[2])
    p = np.array([coef[0], coef[1], a, lt])
    J = np.empty((n, 4))
    for i in range(4):
        h = 1e-6 * max(1.0, abs(p[i]))
        dp = np.zeros(4)
        dp[i] = h
        J[:, i] = (model(p + dp) - model(p - dp)) / (2 * h)
    if fixed_a:
        J = J[:, [0, 1, 3]]
    s2 = rss / max(n - k, 1)
    try:
        cov = s2 * np.linalg.inv(J.T @ J)
    except np.linalg.LinAlgError:
        return float("nan"), float("nan")
    d = np.sqrt(np.clip(np.diag(cov), 0, None))
    return (float("nan"), float(d[2])) if fixed_a else (float(d[2]), float(d[3]))


def compare_models(t, v):
    """Fit exponential, stretched exponential and Mittag-Leffler to one rest.

    Returns {name: fit}, with delta_aic relative to the best of the three.
    """
    fits = {"exp": fit_relaxation(t, v, "ml", a_bounds=(1.0, 1.0)),
            "kww": fit_relaxation(t, v, "kww", a_bounds=(0.05, 1.0)),
            "ml": fit_relaxation(t, v, "ml")}
    best = min(f["aic"] for f in fits.values())
    for f in fits.values():
        f["delta_aic"] = f["aic"] - best
    return fits


def local_log_slope(t, v, smooth=9):
    """dV / d ln t on a log-subsampled rest, lightly smoothed.

    The post-plating rest is not one relaxation: plated lithium holds the cell
    near 0 V until it has dissolved or intercalated, and the voltage then jumps
    to the graphite OCV.  That jump is the peak of dV/d ln t.
    """
    lt = np.log(np.asarray(t, dtype=float))
    s = np.gradient(np.asarray(v, dtype=float), lt)
    if smooth > 1:
        s = np.convolve(s, np.ones(smooth) / smooth, mode="same")
    return s


def plating_marker(t, v, t_min=30.0, n_grid=600, smooth_dec=0.1):
    """Time and height of the final voltage step in a post-plating rest.

    Returns (t_step, v_before, v_after): t_step is where dV/d ln t peaks after
    t_min, v_before / v_after the voltages a factor 3 either side of it.

    Pass the full-resolution rest.  It is resampled on a uniform ln t grid,
    smoothed over `smooth_dec` decades, and the peak is refined by a parabola
    through its neighbours, so t_step is not quantised to the sample grid.
    """
    t = np.asarray(t, dtype=float)
    v = np.asarray(v, dtype=float)
    t, v = t[t > 0], v[t > 0]
    lt = np.linspace(np.log(t[0]), np.log(t[-1]), n_grid)
    vi = np.interp(lt, np.log(t), v)
    w = max(1, int(round(smooth_dec * np.log(10) / (lt[1] - lt[0]))))
    vi = np.convolve(np.pad(vi, w, mode="edge"), np.ones(2 * w + 1) / (2 * w + 1),
                     mode="same")[w:-w]
    s = np.gradient(vi, lt)
    cand = np.flatnonzero(lt >= np.log(t_min))
    cand = cand[(cand > 0) & (cand < n_grid - 1)]
    i = cand[np.argmax(s[cand])]
    y0, y1, y2 = s[i - 1], s[i], s[i + 1]
    den = y0 - 2 * y1 + y2
    shift = 0.5 * (y0 - y2) / den if den < 0 else 0.0
    ts = float(np.exp(lt[i] + np.clip(shift, -1, 1) * (lt[1] - lt[0])))
    tb = np.interp(ts / 3.0, t, v)
    ta = np.interp(min(ts * 3.0, t[-1]), t, v)
    return ts, float(tb), float(ta)


# --------------------------------------------------------------------------
# Neware loader
# --------------------------------------------------------------------------

def _rest_trace(times, volts):
    """Rest samples as (t, V) with t from the moment of interruption.

    The logger repeats the last on-load value for the first 1-2 s; those points
    are dropped so t=1 s is the first genuinely relaxed sample.
    """
    t = times - times[0]
    v = volts
    j = 0
    while j + 1 < len(v) and v[j + 1] == v[0]:
        j += 1
    return t[j:], v[j:]


def load_neware_rests(path, min_duration=3600.0):
    """All rests of at least `min_duration` seconds in one Neware export.

    Returns (cell_name, [dict(cycle, step, after, t, v, v_before, i_before)]),
    where `after` is the State of the step that preceded the rest (in a graphite
    half-cell fast-charge test: "CC DChg" = fast lithiation with plating, "CC Chg" = C/10 delithiation),
    v_before / i_before its last voltage (mV) and current (mA).
    """
    import os
    import pandas as pd

    x = pd.ExcelFile(path)
    detail = next(s for s in x.sheet_names if s.startswith("Detail"))
    d = x.parse(detail)
    t = pd.to_timedelta(d["Relative Time(h:min:s.ms)"].astype(str)) \
        .dt.total_seconds().to_numpy()
    step = d["Steps"].to_numpy()
    state = d["State"].astype(str).to_numpy()
    cycle = d["Cycle"].to_numpy()
    V = d["Voltage(mV)"].to_numpy(dtype=float)
    I = d["Current(mA)"].to_numpy(dtype=float)

    out = []
    for s in np.unique(step):
        m = np.flatnonzero(step == s)
        if state[m[0]] != "Rest" or t[m[-1]] - t[m[0]] < min_duration:
            continue
        prev = np.flatnonzero(step == s - 1)
        if len(prev) == 0:
            continue
        tr, vr = _rest_trace(t[m], V[m])
        out.append(dict(cycle=int(cycle[m[0]]), step=int(s),
                        after=state[prev[-1]], t=tr, v=vr,
                        v_before=float(V[prev[-1]]),
                        i_before=float(I[prev[-1]])))
    name = os.path.basename(path).rsplit(".", 1)[0]
    return name, out

