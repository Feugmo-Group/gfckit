"""Grid-refinement table for the L1 Caputo scheme.

Test functions u = t^beta on [0, 5] with the exact Caputo derivative
    ^C D^alpha t^beta = Gamma(beta+1)/Gamma(beta+1-alpha) t^(beta-alpha),   beta > 0
(a constant has zero Caputo derivative and is excluded).  Errors are measured on the
interior, i.e. after discarding the first quarter of the grid (the same samples the
tests and the estimators leave out), as relative error against the exact value.

Writes data/synthetic/memory_kernel/l1_convergence.txt
"""
import os
import numpy as np
import jax
import jax.numpy as jnp

from gfckit.operators import caputo_L1, gamma

jax.config.update("jax_enable_x64", True)
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "synthetic", "memory_kernel")
os.makedirs(OUT, exist_ok=True)

L = ["L1 Caputo scheme, u = t^beta on [0,5], interior = last 3/4 of the grid (first quarter discarded)",
     "alpha  beta   N      h        median rel.err   max rel.err    observed order (median)"]
for alpha in (0.3, 0.5, 0.7):
    for beta in (alpha, 1.0, 2.0):
        prev = None
        for N in (500, 1000, 2000, 4000, 8000):
            t = jnp.linspace(0.0, 5.0, N)
            h = float(t[1] - t[0])
            d = caputo_L1(t ** beta, h, alpha)
            ex = jnp.exp(jax.scipy.special.gammaln(beta + 1) - jax.scipy.special.gammaln(beta + 1 - alpha)) * t ** (beta - alpha)
            rel = jnp.abs(d - ex)[N // 4:] / jnp.abs(ex)[N // 4:]
            med, mx = float(jnp.median(rel)), float(jnp.max(rel))
            order = "" if prev is None else f"{np.log2(prev / med):.2f}"
            L.append(f"{alpha:.1f}   {beta:.1f}   {N:5d}  {h:.5f}  {med:.3e}       {mx:.3e}      {order}")
            prev = med
print("\n".join(L))
open(os.path.join(OUT, "l1_convergence.txt"), "w").write("\n".join(L) + "\n")
