"""Slope-coverage and keystone checks (definitions and numbers behind the dynamic-range
and ambiguity statements).

 coverage  model: (w_lo D^a_lo + w_hi D^a_hi) u = S with zero sink and constant forcing,
           u(t) = L^-1[ S / (s (w_lo s^a_lo + w_hi s^a_hi)) ] (fixed Talbot, M=48).
           Window of D decades centred on the crossover t* = ((w_hi/w_lo))^(1/(a_hi-a_lo)) ... see below.
           coverage(D) = (slope at window start - slope at window end)/(a_hi - a_lo), slope = d log u/d log t.
           Numerical range: t* x 10^[-10, 10] (20 decades, 800 points), versus the 8 decades plotted
           (t = 10^[-4,4], 200 points, window centred at t = 1) in dynamic_range_study.py.
 keystone  reference {0.3,0.8}, weights {0.6,0.4}; window of 2 decades sampled at 300 log-spaced points;
           candidates 55 x 55 orders (a_lo < a_hi) x 61 weights; amplitude and offset projected out; floor 1% RMS.
           The first window is centred at t = 1; the crossover of this reference is at t* = 0.444.

Writes data/synthetic/memory_kernel/range_checks.txt
"""
import os
import sys
import numpy as np
import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dynamic_range_cases as drc
from gfckit.laplace import distributed_order_response
from gfckit import identifiability as idf

jax.config.update("jax_enable_x64", True)
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "synthetic", "memory_kernel")
os.makedirs(OUT, exist_ok=True)
L = []


def say(s):
    print(s, flush=True)
    L.append(s)


say("== slope-coverage windows (zero sink, constant forcing), 90% target ==")
say("orders      weights     t*       D(90%)  slope@start  slope@end   frac@2  frac@3")
for al, wt in ((((0.2, 0.9), (0.5, 0.5))), ((0.3, 0.8), (0.5, 0.5)), ((0.3, 0.8), (0.6, 0.4)), ((0.4, 0.7), (0.5, 0.5))):
    need, f2, f3 = drc.required(al, wt)
    (a_lo, a_hi), (w_lo, w_hi) = al, wt
    tc = 1.0 / (w_lo / w_hi) ** (1.0 / (a_hi - a_lo))
    t = tc * jnp.logspace(-10.0, 10.0, 800)
    u = distributed_order_response(al, wt, t, lam=0.0, S=1.0)
    lt = np.log(np.asarray(t))
    sl = np.gradient(np.log(np.asarray(u)), lt)
    s0 = np.interp(np.log(tc * 10 ** (-need / 2)), lt, sl)
    s1 = np.interp(np.log(tc * 10 ** (need / 2)), lt, sl)
    say(f"{str(al):<11} {str(wt):<11} {tc:6.3f}  {need:6.3f}  {s0:10.3f}  {s1:9.3f}  {f2:6.2f}  {f3:6.2f}")
say("numerical range: t* x 10^[-10,10] (20 decades, 800 log-spaced points), D from 0.25 to 16 in steps of 0.25, linear interpolation of coverage(D)")

say("")
say("== keystone: window centred t=1 vs window centred on the crossover t*=0.444 ==")
orders, w = (0.3, 0.8), (0.6, 0.4)
tc = 1.0 / (w[0] / w[1]) ** (1.0 / (orders[1] - orders[0]))


def sweep_at(centre, D, n_t=300, n_a=55, n_w=61):
    t = centre * jnp.logspace(-D / 2, D / 2, n_t)
    response = idf.make_response(t)
    u_ref = response(orders[0], orders[1], w[0])
    a_grid = np.linspace(idf.A_MIN, idf.A_MAX, n_a)
    lo, hi = np.array(np.meshgrid(a_grid, a_grid, indexing="ij")).reshape(2, -1)
    keep = lo < hi
    lo, hi = lo[keep], hi[keep]
    wg = np.linspace(0.0, 1.0, n_w)
    LO, HI, WW = np.repeat(lo, n_w), np.repeat(hi, n_w), np.tile(wg, len(lo))
    fn = jax.jit(jax.vmap(lambda a, b, ww: idf.match_residual(u_ref, response(a, b, ww))))
    r = np.asarray(fn(jnp.array(LO), jnp.array(HI), jnp.array(WW)))
    return LO, HI, WW, np.where(np.isfinite(r), r, np.inf)


for label, centre in (("centre t = 1", 1.0), (f"centre t* = {tc:.3f}", tc)):
    sw = sweep_at(centre, 2.0)
    gap, best = idf.max_gap(orders, w, sw, 0.01)
    a1, a2, ww, res = best
    say(f"{label}: twin ({a1:.3f},{a2:.3f}) weights ({ww:.2f},{1 - ww:.2f}); RMS {res:.4%}; "
        f"W1 normalised {gap:.4f} ({gap:.1%}); unnormalised W1 = {gap * (idf.A_MAX - idf.A_MIN):.5f}")
say("normalisation: W1 divided by the width of the admissible order axis, 0.95 - 0.05 = 0.90")
open(os.path.join(OUT, "range_checks.txt"), "w").write("\n".join(L) + "\n")
