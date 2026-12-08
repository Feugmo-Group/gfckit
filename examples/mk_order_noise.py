"""Single-order recovery under noise, with repeated realizations.

u(t) = t^alpha on [0, 5] (N = 2000), additive Gaussian noise whose standard deviation is the stated
fraction of the standard deviation of the clean trajectory.  Integral (weak) and derivative (strong)
estimators with the grids of order_identification.py.  The weak grid (step 0.005) contains alpha = 0.5,
so a second truth (alpha = 0.4725, midway between two grid nodes) is run as well.  200 realizations per level.

Writes data/synthetic/memory_kernel/order_noise.txt
"""
import os
import numpy as np
import jax
import jax.numpy as jnp

from gfckit.generate import analytic_powerlaw
from gfckit.identify import recover_order_strong, recover_order_weak

jax.config.update("jax_enable_x64", True)
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "synthetic", "memory_kernel")
os.makedirs(OUT, exist_ok=True)

N, REPS = 2000, 200
t = jnp.linspace(0.0, 5.0, N)
ds = float(t[1] - t[0])
gs, gw = jnp.linspace(0.05, 1.0, 96), jnp.linspace(0.05, 1.5, 291)
strong = jax.jit(lambda u: recover_order_strong(u, ds, gs))
weak = jax.jit(lambda u: recover_order_weak(u, t, gw))
L = [f"u = t^alpha, N={N}, {REPS} realizations per level; mean ± sd (5th-95th percentile)"]
for alpha in (0.5, 0.4725):
    u0, _ = analytic_powerlaw(t, alpha)
    sd = float(jnp.std(u0))
    L.append(f"truth alpha = {alpha}")
    for nz in (0.0, 0.005, 0.01, 0.02, 0.05, 0.10):
        n = 1 if nz == 0 else REPS
        s_, w_ = [], []
        for r in range(n):
            u = u0 + nz * sd * jax.random.normal(jax.random.PRNGKey(10_000 + r), (N,))
            s_.append(float(strong(u)))
            w_.append(float(weak(u)))
        f = lambda x: f"{np.mean(x):.3f} ± {np.std(x):.3f} ({np.percentile(x, 5):.3f}-{np.percentile(x, 95):.3f})"
        L.append(f"  noise {nz:5.1%}: integral {f(w_)}   derivative {f(s_)}")
print("\n".join(L))
open(os.path.join(OUT, "order_noise.txt"), "w").write("\n".join(L) + "\n")
