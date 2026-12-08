"""Tempered-kernel recovery with matched convolution histories.

The strong-form estimator in `gfckit.identify` keeps `n_lag` memory weights, while
the generator in `gfckit.generate` uses the full history.  This script separates the
two effects:

  stage "check"    truncated vs full-history loss at the generating parameters
  stage "recover"  clean recovery for C = 1..4 conditions, truncated vs full history
  stage "surface"  loss surfaces over (alpha, lambda) for C = 1 and C = 4
  stage "noise"    repeated noise realizations; both parameters, both estimators
  stage "forward"  independent forward model (Talbot inversion) and time-step check

Conditions follow u_c(t) = v(k_c t); each condition is solved on its own internal
grid s = k_c dt n (step k_c dt), so the estimator sees the data on that grid.

Run:  python mk_multicondition.py [stage ...]      (default: all)
Results are written to data/synthetic/memory_kernel/.
"""
import os
import sys
import time

import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize

from gfckit.generate import build_conditions, build_conditions_native, solve_gfode_constant
from gfckit.operators import tempered_powerlaw_L1_weights, apply_gfd
from gfckit.laplace import talbot_inverse

jax.config.update("jax_enable_x64", True)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "data", "synthetic", "memory_kernel")
os.makedirs(OUT, exist_ok=True)

ALPHA, LAM, C_SINK, DT = 0.5, 0.5, 1.0, 0.02
RATES = [0.6, 0.85, 1.1, 1.4]
N_LAG, N_SKIP = 250, 250
A_RANGE, L_RANGE = (0.1, 0.9), (0.05, 1.5)

# name -> (rates, number of samples per condition)
CONFIGS = {
    "C1 (baseline)": ([0.6], 600),
    "C1 (same internal-time span as C4)": ([0.6], 1400),
    "C1 (same sample count as C4)": ([0.6], 2400),
    "C4": (RATES, 600),
}


# ---------------------------------------------------------------- objectives
def strong_loss_fn(u_list, ds_list, n_lag, n_skip=N_SKIP, c=C_SINK):
    """Operator-residual loss over conditions with n_lag memory weights; the first
    n_skip samples are excluded from the residual in every case."""
    u_arr, ds_arr = jnp.stack(u_list), jnp.array(ds_list)

    def one(u, ds, a, l):
        w = tempered_powerlaw_L1_weights(a, l, n_lag, ds)
        return jnp.mean((apply_gfd(u, w)[n_skip:] - c) ** 2)

    return jax.jit(lambda a, l: jnp.mean(jax.vmap(lambda u, ds: one(u, ds, a, l))(u_arr, ds_arr)))


def weak_loss_fn(u_list, rates, N, c=C_SINK):
    """Forward-simulation misfit; each condition solved on its own grid."""
    data = [jnp.asarray(u) for u in u_list]
    grids = [jnp.arange(N) * (DT * k) for k in rates]

    @jax.jit
    def lp(a, l):
        tot = 0.0
        for d, g in zip(data, grids):
            tot = tot + jnp.mean((solve_gfode_constant(a, l, c, g) - d) ** 2)
        return tot / len(data)

    return lp


def minimize_loss(lp, n=41, vectorized=True, refine=True):
    """Coarse grid, then Nelder-Mead on log-loss from the best node (interior of
    the box; returns (alpha, lambda, loss))."""
    ag, lg = np.linspace(*A_RANGE, n), np.linspace(*L_RANGE, n)
    A, L = np.meshgrid(ag, lg, indexing="ij")
    if vectorized:
        vals = np.asarray(jax.jit(jax.vmap(lp))(jnp.asarray(A.ravel()), jnp.asarray(L.ravel())))
    else:
        vals = np.array([float(lp(a, l)) for a, l in zip(A.ravel(), L.ravel())])
    i = int(np.nanargmin(vals))
    x0 = np.array([A.ravel()[i], L.ravel()[i]])
    if not refine:
        return float(x0[0]), float(x0[1]), float(vals[i])

    def f(x):
        if not (0.01 < x[0] < 0.99 and 1e-3 < x[1] < 5.0):
            return 1e6
        return np.log10(float(lp(x[0], x[1])) + 1e-300)

    r = minimize(f, x0, method="Nelder-Mead",
                 options=dict(xatol=1e-7, fatol=1e-9, maxiter=600, initial_simplex=
                              x0 + np.array([[0, 0], [0.02, 0], [0, 0.05]])))
    return float(r.x[0]), float(r.x[1]), float(10 ** r.fun)


# --------------------------------------------------------------------- stages
def stage_check():
    print("== truncated vs full history, one condition (k=0.6, N=600, clean) ==")
    _, u, ds = build_conditions(ALPHA, LAM, C_SINK, [0.6], 600, DT)
    out = {}
    for label, n_lag in (("truncated (250 lags)", 250), ("full history (600 lags)", 600)):
        lp = strong_loss_fn(u, ds, n_lag)
        truth = float(lp(ALPHA, LAM))
        a, l, best = minimize_loss(lp)
        print(f"  {label}: loss at truth {truth:.4e}; minimum {best:.4e} at "
              f"(alpha={a:.4f}, lambda={l:.4f}); ratio {truth / best:.4g}")
        out[label] = (truth, best, a, l)
    return out


def stage_recover():
    print("== clean recovery vs number of conditions ==")
    rows = []
    for C in (1, 2, 3, 4):
        for gen_name, gen in (("interpolated", build_conditions),
                              ("native grids", build_conditions_native)):
            _, u, ds = gen(ALPHA, LAM, C_SINK, RATES[:C], 600, DT)
            for est, n_lag in (("truncated", 250), ("full", 600)):
                a, l, loss = minimize_loss(strong_loss_fn(u, ds, n_lag))
                rows.append((C, gen_name, est, a, l, loss))
                print(f"  C={C}  generator={gen_name:28s} estimator={est:9s} "
                      f"alpha={a:.4f} lambda={l:.4f}  min loss={loss:.2e}")
    np.save(os.path.join(OUT, "recover_clean.npy"), np.array(rows, dtype=object), allow_pickle=True)
    return rows


def stage_surface(n=81):
    print("== loss surfaces (full history, clean) ==")
    ag, lg = np.linspace(*A_RANGE, n), np.linspace(*L_RANGE, n)
    A, L = np.meshgrid(ag, lg, indexing="ij")
    res = {"alpha": ag, "lam": lg}
    for tag, (rates, N) in (("C1", CONFIGS["C1 (baseline)"]), ("C4", CONFIGS["C4"])):
        for gen_name, n_lag in (("full", N), ("trunc", N_LAG)):
            _, u, ds = build_conditions_native(ALPHA, LAM, C_SINK, rates, N, DT)
            lp = strong_loss_fn(u, ds, n_lag)
            S = np.asarray(jax.jit(jax.vmap(lp))(jnp.asarray(A.ravel()), jnp.asarray(L.ravel()))).reshape(n, n)
            res[f"{tag}_{gen_name}"] = S
            i = np.unravel_index(np.argmin(S), S.shape)
            print(f"  {tag} {gen_name}: grid minimum {S[i]:.3e} at (alpha={ag[i[0]]:.3f}, lambda={lg[i[1]]:.3f})")
    np.savez(os.path.join(OUT, "loss_surfaces.npz"), **res)


def stage_profile():
    """Profile loss over alpha (minimum over lambda, step 0.005, lambda grid contains 0.5) and
    over lambda (minimum over alpha), for truncated and full history, C = 1 and 4."""
    print("== profiles ==")
    ag, lg = np.linspace(0.1, 0.9, 81), np.linspace(0.05, 1.5, 291)
    A, L = np.meshgrid(ag, lg, indexing="ij")
    res = {"alpha": ag, "lam": lg}
    for tag, (rates, N) in (("C1", CONFIGS["C1 (baseline)"]), ("C4", CONFIGS["C4"])):
        _, u, ds = build_conditions_native(ALPHA, LAM, C_SINK, rates, N, DT)
        for hist, n_lag in (("full", N), ("trunc", N_LAG)):
            lp = strong_loss_fn(u, ds, n_lag)
            S = np.asarray(jax.jit(jax.vmap(lp))(jnp.asarray(A.ravel()), jnp.asarray(L.ravel()))).reshape(A.shape)
            res[f"{tag}_{hist}_alpha"] = S.min(axis=1)
            res[f"{tag}_{hist}_lam"] = S.min(axis=0)
            i = np.unravel_index(np.argmin(S), S.shape)
            print(f"  {tag} {hist}: min {S.min():.3e} at ({ag[i[0]]:.3f}, {lg[i[1]]:.3f}); loss at truth {S[np.argmin(abs(ag-.5)), np.argmin(abs(lg-.5))]:.3e}")
    np.savez(os.path.join(OUT, "profiles.npz"), **res)


def one_fit(rates, N, noise, seed):
    _, u, ds = build_conditions_native(ALPHA, LAM, C_SINK, rates, N, DT, noise=noise, seed=seed)
    sa, sl, _ = minimize_loss(strong_loss_fn(u, ds, N))                  # strong form, full history
    wa, wl, _ = minimize_loss(weak_loss_fn(u, rates, N), n=9, vectorized=False)   # weak form
    return sa, sl, wa, wl


REPS = {"C1 (baseline)": 50, "C4": 50,
        "C1 (same internal-time span as C4)": 30, "C1 (same sample count as C4)": 20}


def stage_noise(levels=(0.0, 0.01, 0.03, 0.05, 0.08)):
    print(f"== noise study: realizations per level {REPS} ==")
    res = {}
    for name, (rates, N) in CONFIGS.items():
        for nz in levels:
            n_rep = 1 if nz == 0 else REPS[name]
            t0 = time.time()
            fits = np.array([one_fit(rates, N, nz, 1000 + r) for r in range(n_rep)])   # (rep, 4)
            res[(name, nz)] = fits
            m, s = fits.mean(0), fits.std(0)
            print(f"  {name:38s} noise {nz:4.0%}: strong a={m[0]:.3f}±{s[0]:.3f} l={m[1]:.3f}±{s[1]:.3f} | "
                  f"weak a={m[2]:.3f}±{s[2]:.3f} l={m[3]:.3f}±{s[3]:.3f}   [{time.time() - t0:.0f} s]")
            sys.stdout.flush()
    np.save(os.path.join(OUT, "noise_study.npy"), np.array([res], dtype=object), allow_pickle=True)
    return res


def talbot_solution(t, alpha=ALPHA, lam=LAM, c=C_SINK, M=64):
    """v(t) for (M_{alpha,lam} * v')(t) = c, v(0) = 0:  v_hat = c / (s^2 (s+lam)^(alpha-1))."""
    F = lambda s: c / (s ** 2 * (s + lam) ** (alpha - 1.0))
    return jax.vmap(lambda ti: talbot_inverse(F, ti, M))(t)


def stage_forward():
    print("== independent forward model (Talbot inversion), one condition k=0.6 ==")
    k = 0.6
    rows = []
    for N in (300, 600, 1200, 2400):
        dt = 12.0 / N                      # same horizon, finer steps
        s = jnp.arange(1, N) * dt * k
        v_ref = jnp.concatenate([jnp.zeros(1), talbot_solution(s)])
        v_l1 = solve_gfode_constant(ALPHA, LAM, C_SINK, jnp.arange(N) * dt * k)
        err = float(jnp.max(jnp.abs(v_l1 - v_ref)) / jnp.max(jnp.abs(v_ref)))
        # fit the L1 estimator to the Talbot data (independent of the L1 generator)
        u, ds = [v_ref], [k * dt]
        n_skip = N // 2.4 if N != 600 else 250
        n_skip = int(round(n_skip))
        a, l, _ = minimize_loss(strong_loss_fn(u, ds, N, n_skip))
        wl = jax.jit(lambda aa, ll: jnp.mean((solve_gfode_constant(aa, ll, C_SINK, jnp.arange(N) * dt * k) - v_ref) ** 2))
        wa, wl_, _ = minimize_loss(wl, n=9, vectorized=False)
        rows.append((N, dt, err, a, l, wa, wl_))
        print(f"  N={N:5d} dt={dt:.4f}: max rel. difference L1 vs Talbot {err:.2e}; "
              f"strong fit ({a:.4f}, {l:.4f}); weak fit ({wa:.4f}, {wl_:.4f})")
        sys.stdout.flush()
    np.save(os.path.join(OUT, "forward_check.npy"), np.array(rows))
    return rows


if __name__ == "__main__":
    stages = sys.argv[1:] or ["check", "recover", "surface", "forward", "noise"]
    for s in stages:
        globals()["stage_" + s]()
