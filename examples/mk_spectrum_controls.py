"""Numerical controls for the two-order spectrum benchmark: direct two-order fit and
constrained-simplex fit (exact zero weights allowed), evaluated with the same
objective, nuisance parameters (mu, S0) and grids as the softmax fits.

Benchmark: orders {0.3, 0.8}, weights {0.6, 0.4}, mu = 0.02, S0 = 0.03, dt = 0.03, 800 steps.
Objective (as in recover_order_spectrum): mean((u_model - u)^2)/mean(u^2) + 1e-5 mean(diff(w)^2).

  generating   loss of the generating spectrum on both grids (mu, S0 refitted, then at truth)
  twoorder     least squares over (alpha1, alpha2, w, mu, S0), multistart; no grid involved
  simplex      SLSQP over the simplex w >= 0, sum w = 1 (+ mu, S0); 25-node and on-grid grids

Writes data/synthetic/memory_kernel/spectrum_controls.txt
"""
import os
import sys
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import least_squares, minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spectrum_forward_check as sf
from gfckit.complex import spectrum_design, forward_multiterm_spectrum

jax.config.update("jax_enable_x64", True)
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "synthetic", "memory_kernel")
os.makedirs(OUT, exist_ok=True)
LINES = []


def say(s):
    print(s, flush=True)
    LINES.append(s)


t, u = sf.data()
N, DT, RIDGE = u.shape[0], sf.DT, sf.RIDGE
scale = float(jnp.mean(u ** 2)) + 1e-12


def objective(w, um):
    return float(jnp.mean((um - u) ** 2) / scale + RIDGE * jnp.mean(jnp.diff(jnp.asarray(w)) ** 2))


def generating():
    say("generating spectrum, same objective (mu, S0 at truth / refitted)")
    for name, grid, how in (("25-node, split", sf.GRID25, "split"), ("on-grid (contains 0.3, 0.8)", sf.GRIDON, "exact")):
        fwd = sf.model(grid, u)
        w = sf.truth_weights(grid, how)
        at_truth = objective(w, fwd(jnp.asarray(w), 0.02, 0.03))
        mu, S = sf.refit(fwd, u, w)
        refit = objective(w, fwd(jnp.asarray(w), mu, S))
        d_ = float(jnp.mean((fwd(jnp.asarray(w), mu, S) - u) ** 2) / scale)
        say(f"  {name}: loss {at_truth:.3e} at truth (mu,S0)=(0.02,0.03); {refit:.3e} refitted ({mu:.4f},{S:.4f}); "
            f"refitted data term {d_:.3e}, ridge term {refit - d_:.3e}")


def twoorder():
    say("direct two-order fit over (alpha1, alpha2, w, mu, S0), no grid; L1 weights recomputed per order")

    def fwd_pair(p):
        a1, a2, w, mu, S = p
        G, tri, lag = spectrum_design(jnp.stack([a1, a2]), N, DT)
        return forward_multiterm_spectrum(jnp.stack([w, 1.0 - w]), G, tri, lag, mu, S, 0.0)

    res = jax.jit(lambda p: (fwd_pair(p) - u) / jnp.sqrt(scale * N))
    jac = jax.jit(jax.jacfwd(res))
    rng = np.random.default_rng(0)
    starts = [(0.3, 0.8, 0.6, 0.02, 0.03), (0.2, 0.9, 0.5, 0.05, 0.03), (0.45, 0.55, 0.5, 0.02, 0.03)]
    starts += [(rng.uniform(0.05, 0.5), rng.uniform(0.5, 0.97), rng.uniform(0.2, 0.8), rng.uniform(0.005, 0.1),
                rng.uniform(0.01, 0.06)) for _ in range(9)]
    rows = []
    for p0 in starts:
        r = least_squares(lambda p: np.asarray(res(p)), p0, jac=lambda p: np.asarray(jac(p)),
                          bounds=([0.02, 0.02, 0.0, 0.0, 0.0], [0.98, 0.98, 1.0, 5.0, 5.0]), xtol=1e-14, ftol=1e-14, gtol=1e-14)
        a1, a2, w, mu, S = r.x
        um = fwd_pair(r.x)
        rows.append((2 * r.cost, r.x, sf.r2(u, um)))
    rows.sort(key=lambda x: x[0])
    for loss, x, rr in rows:
        say(f"  start-converged: alpha=({x[0]:.3f},{x[1]:.3f}) w=({x[2]:.3f},{1 - x[2]:.3f}) mu={x[3]:.4f} S0={x[4]:.4f}; "
            f"data loss {loss:.3e}, R2 {rr:.9f}")


def simplex():
    say("constrained simplex (SLSQP, w >= 0, sum w = 1, exact zeros allowed), mu and S0 fitted; loss = data + ridge*mean(diff(w)^2)")
    for ridge in (RIDGE, 0.0):
        say(f"  ridge = {ridge:g}")
        for gname, grid in (("25-node", sf.GRID25), ("on-grid", sf.GRIDON)):
            fwd = sf.model(grid, u)
            J = len(grid)

            def obj(x, ridge=ridge):
                w = x[:J]
                um = fwd(w, x[J], x[J + 1])
                return (jnp.mean((um - u) ** 2) / scale + ridge * jnp.mean(jnp.diff(w) ** 2))

            vg = jax.jit(jax.value_and_grad(obj))
            rng = np.random.default_rng(1)
            starts = {"uniform": np.ones(J) / J}
            for s_ in (1, 2, 3):
                starts[f"dirichlet{s_}"] = rng.dirichlet(np.ones(J))
            for name, w0 in starts.items():
                x0 = np.concatenate([w0, [0.02, 0.03]])
                r = minimize(lambda x: tuple(np.asarray(v, dtype=float) for v in vg(jnp.asarray(x))), x0, jac=True,
                             method="SLSQP", bounds=[(0, 1)] * J + [(0, 5), (0, 5)],
                             constraints=[{"type": "eq", "fun": lambda x: np.sum(x[:J]) - 1.0, "jac": lambda x: np.r_[np.ones(J), 0, 0]}],
                             options={"maxiter": 3000, "ftol": 1e-16})
                w = np.clip(r.x[:J], 0, None)
                um = fwd(jnp.asarray(w), r.x[J], r.x[J + 1])
                data = float(jnp.mean((um - u) ** 2) / scale)
                nz = [(round(float(a), 2), round(float(b), 3)) for a, b in zip(grid, w) if b > 1e-6]
                say(f"    {gname} {name}: loss {r.fun:.3e} (data {data:.3e}), R2 {sf.r2(u, um):.8f}, mean order {float((w * grid).sum()):.3f}, "
                    f"{len(nz)} nonzero weights; largest {sorted(nz, key=lambda x: -x[1])[:3]}")


def twoorder_noise(reps=20, levels=(0.001, 0.01, 0.03)):
    say("direct two-order fit under additive Gaussian noise (sd = level x sd of the clean curve), "
        f"{reps} realizations, 4 starts each, best of starts")

    def fwd_pair(p):
        a1, a2, w, mu, S = p
        G, tri, lag = spectrum_design(jnp.stack([a1, a2]), N, DT)
        return forward_multiterm_spectrum(jnp.stack([w, 1.0 - w]), G, tri, lag, mu, S, 0.0)

    fwd_j = jax.jit(fwd_pair)
    for lev in levels:
        out = []
        for r in range(reps):
            rng = np.random.default_rng(500 + r)
            y = np.asarray(u) + lev * float(jnp.std(u)) * rng.standard_normal(N)
            res = jax.jit(lambda p: (fwd_pair(p) - y) / jnp.sqrt(scale * N))
            jac = jax.jit(jax.jacfwd(res))
            best = None
            for p0 in ((0.3, 0.8, 0.6, 0.02, 0.03), (0.2, 0.9, 0.5, 0.05, 0.03),
                       (0.4, 0.6, 0.5, 0.02, 0.03), (0.1, 0.7, 0.3, 0.01, 0.03)):
                q = least_squares(lambda p: np.asarray(res(p)), p0, jac=lambda p: np.asarray(jac(p)),
                                  bounds=([0.02, 0.02, 0.0, 0.0, 0.0], [0.98, 0.98, 1.0, 5.0, 5.0]))
                if best is None or q.cost < best.cost:
                    best = q
            a1, a2, w = best.x[:3]
            if a1 > a2:
                a1, a2, w = a2, a1, 1 - w
            out.append((a1, a2, w))
        o = np.array(out)
        say(f"  noise {lev:6.1%}: alpha1 {o[:, 0].mean():.3f}±{o[:, 0].std():.3f}, alpha2 {o[:, 1].mean():.3f}±{o[:, 1].std():.3f}, "
            f"w1 {o[:, 2].mean():.3f}±{o[:, 2].std():.3f}   (truth 0.300, 0.800, 0.600)")


if __name__ == "__main__":
    for name in (sys.argv[1:] or ["generating", "twoorder", "simplex", "twoorder_noise"]):
        globals()[name]()
    open(os.path.join(OUT, "spectrum_controls.txt"), "w").write("\n".join(LINES) + "\n")
