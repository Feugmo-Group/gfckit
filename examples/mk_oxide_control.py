"""Matched single-order relaxation control for the synthetic oxide-growth curve.

Fits the same L1 relaxation equation used by the distributed-order estimator,
    (^C D^alpha u)(t) + mu u(t) = S,   u(0) fixed,
with ONE continuous order alpha, a fitted sink mu and a fitted forcing S, to the
700-step reduced oxide-growth trajectory.  Compares with the offset power law and
with the cached distributed-order fit (same data, same grid, same R^2 definition).

Writes data/synthetic/memory_kernel/oxide_control.txt.
"""
import os
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import least_squares

from gfckit.complex import spectrum_design, forward_multiterm_spectrum
from gfckit.physics import simulate_pdm_film_growth
from gfckit.identify import powerlaw_reconstruction

jax.config.update("jax_enable_x64", True)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "data", "synthetic", "memory_kernel")
os.makedirs(OUT, exist_ok=True)


def r2(u, um):
    return float(1.0 - jnp.sum((u - um) ** 2) / jnp.sum((u - jnp.mean(u)) ** 2))


t, u, _ = simulate_pdm_film_growth(nsteps=700, dt=0.02)
N, dt, u0 = u.shape[0], float(t[1] - t[0]), u[0]
scale = float(jnp.mean(u ** 2))


def model(p):
    a, mu, S = p
    G, tri, lag = spectrum_design(jnp.asarray([a]), N, dt)
    return forward_multiterm_spectrum(jnp.ones(1), G, tri, lag, mu, S, u0)


resid = jax.jit(lambda p: (model(p) - u) / jnp.sqrt(scale * N))
jac = jax.jit(jax.jacfwd(resid))

best = None
starts = [(a0, mu0, S0) for a0 in (0.3, 0.5, 0.7, 0.9) for mu0 in (0.01, 0.1, 1.0) for S0 in (0.5, 2.0)]
for p0 in starts:
    try:
        r = least_squares(lambda p: np.asarray(resid(p)), p0, jac=lambda p: np.asarray(jac(p)),
                          bounds=([0.02, 0.0, -50.0], [0.999, 50.0, 50.0]), xtol=1e-12, ftol=1e-12, gtol=1e-12)
    except Exception as e:                                   # a start can fail inside the solver
        print("start", p0, "failed:", e)
        continue
    if best is None or r.cost < best.cost:
        best = r
a, mu, S = best.x
um = model(best.x)
a_pl, r2_pl = powerlaw_reconstruction(t, u)
cache = np.load(os.path.join(HERE, "data", "synthetic", "order_spectra_fits.npz"), allow_pickle=True)
r2_pl_c, r2_dist_c, a_pl_c = cache["pdm_passivation__r2"]
w = cache["pdm_passivation__w"]
grid = np.linspace(0.1, 0.95, 25)
lines = [
    f"data: simulate_pdm_film_growth(nsteps=700, dt=0.02): N={N}, u0={float(u0):.4f}, u_end={float(u[-1]):.4f}",
    f"single-order L1 relaxation (alpha, mu, S fitted; u0 fixed): alpha={a:.4f}, mu={mu:.4f}, S={S:.4f}, R2={r2(u, um):.6f}",
    f"offset power law A t^alpha + B (recomputed now): alpha={a_pl:.3f}, R2={r2_pl:.4f}",
    f"offset power law (cached fit):          alpha={float(a_pl_c):.3f}, R2={float(r2_pl_c):.4f}",
    f"distributed-order fit (cached fit):     R2={float(r2_dist_c):.5f}; weight-mean order={float((w*grid).sum()):.3f}, "
    f"mass within 0.05 of the mean={float(w[np.abs(grid-(w*grid).sum())<=0.05].sum()):.3f}",
    f"R2 gain of distributed over single order: {float(r2_dist_c) - r2(u, um):+.6f}",
]
print("\n".join(lines))
open(os.path.join(OUT, "oxide_control.txt"), "w").write("\n".join(lines) + "\n")
np.savez(os.path.join(OUT, "oxide_control.npz"), t=np.asarray(t), u=np.asarray(u), u_single=np.asarray(um),
         params=best.x)
