"""Per-cell table for the real-cell power-law fits (all 20 cells, accepted and excluded).

For each cell: number of capacity points, first and last cycle used, window width in
decades, capacity reference (first point) and total fade, fitted power-law exponent
(upper search bound 1.6), R^2, status with the reason for exclusion, residual
diagnostics (lag-1 autocorrelation, Durbin-Watson), curvature of log(loss) against
log(cycle) (positive = accelerating, as at a knee), and 95% intervals from two
residual bootstraps: i.i.d. (as before) and moving-block (dependence-aware).

Preprocessing as in real_window.py: cycle > 0; loss = capacity(first point) - capacity;
keep strictly positive loss (first-positive-loss rule); at least 20 points; cycle number
is the time proxy.  Exponents are descriptive power-law exponents of the capacity loss.

Writes data/real/real_cell_table.csv and data/real/real_cell_table.txt
"""
import csv
import os
import numpy as np
import jax
import jax.numpy as jnp

from gfckit.identify import recover_order_weak
from gfckit.real_data import load_oxford, load_zhang_capacity

jax.config.update("jax_enable_x64", True)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(HERE, "data", "real")
AMAX, MIN_POINTS, N_BOOT, BLOCK = 1.6, 20, 200, 10
GRID = jnp.linspace(0.05, AMAX, int(round((AMAX - 0.05) / 0.00775)) + 1)


def prep(cycle, cap):
    cycle, cap = np.asarray(cycle, float), np.asarray(cap, float)
    k = cycle > 0
    cycle, cap = cycle[k], cap[k]
    ref = cap[0]
    loss = ref - cap
    k = loss > 0
    return cycle[k], loss[k], ref, int(len(cycle))


def fit(c, l):
    a = float(recover_order_weak(jnp.asarray(l), jnp.asarray(c), GRID))
    Phi = np.stack([c ** a, np.ones_like(c)], axis=1)
    coef, *_ = np.linalg.lstsq(Phi, l, rcond=None)
    f = Phi @ coef
    r2 = 1 - np.sum((l - f) ** 2) / np.sum((l - l.mean()) ** 2)
    return a, float(r2), f


def boot(c, l, f, a_hat, rng, block):
    res = l - f
    n = res.size
    out = []
    for _ in range(N_BOOT):
        if block <= 1:
            r = rng.choice(res, size=n, replace=True)
        else:
            nb = int(np.ceil(n / block))
            st = rng.integers(0, n - block + 1, size=nb)
            r = np.concatenate([res[s:s + block] for s in st])[:n]
        out.append(float(recover_order_weak(jnp.asarray(f + r), jnp.asarray(c), GRID)))
    return np.percentile(out, [2.5, 97.5])


cells = []
for name, v in sorted(load_oxford(os.path.join(ROOT, "oxford", "oxford.mat"), n_dva=2).items()):
    cells.append(("Oxford", name, v["cycle"], v["capacity_mAh"]))
for (temp, cell), (cyc, cap) in sorted(load_zhang_capacity(os.path.join(ROOT, "zhang2020")).items()):
    cells.append(("Zhang", f"{temp}C-{cell}", cyc, cap))

rows = []
for ds, name, cyc, cap in cells:
    c, l, ref, n_all = prep(cyc, cap)
    if len(c) < MIN_POINTS:
        rows.append(dict(dataset=ds, cell=name, n_points=len(c), status="too few points"))
        continue
    a, r2, f = fit(c, l)
    res = l - f
    ac1 = float(np.corrcoef(res[:-1], res[1:])[0, 1])
    dw = float(np.sum(np.diff(res) ** 2) / np.sum(res ** 2))
    curv = float(np.polyfit(np.log10(c), np.log10(l), 2)[0])
    pinned_hi, pinned_lo = abs(a - AMAX) < 1e-6, abs(a - 0.05) < 1e-6
    if pinned_hi or pinned_lo:
        status, reason = "excluded", "exponent at upper search bound" if pinned_hi else "exponent at lower search bound"
    elif r2 <= 0.95:
        status, reason = "excluded", "R2 <= 0.95"
    else:
        status, reason = "accepted", ""
    rng = np.random.default_rng(0)
    lo_i, hi_i = boot(c, l, f, a, rng, 1)
    lo_b, hi_b = boot(c, l, f, a, np.random.default_rng(0), BLOCK)
    rows.append(dict(dataset=ds, cell=name, n_points=len(c), first_cycle=int(c[0]), last_cycle=int(c[-1]),
                     decades=round(float(np.log10(c[-1] / c[0])), 3), capacity_ref=round(float(ref), 4),
                     fade_fraction=round(float(l[-1] / ref), 4), alpha=round(a, 4), r2=round(r2, 5),
                     status=status, reason=reason, lag1_autocorr=round(ac1, 3), durbin_watson=round(dw, 3),
                     loglog_curvature=round(curv, 3), ci_iid=f"[{lo_i:.3f}, {hi_i:.3f}]",
                     ci_block=f"[{lo_b:.3f}, {hi_b:.3f}]", width_iid=round(float(hi_i - lo_i), 3),
                     width_block=round(float(hi_b - lo_b), 3)))
    print(rows[-1], flush=True)

keys = ["dataset", "cell", "n_points", "first_cycle", "last_cycle", "decades", "capacity_ref", "fade_fraction", "alpha", "r2",
        "status", "reason", "lag1_autocorr", "durbin_watson", "loglog_curvature", "ci_iid", "ci_block", "width_iid", "width_block"]
with open(os.path.join(ROOT, "real_cell_table.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)

ok = [r for r in rows if r.get("status") == "accepted"]
ex = [r for r in rows if r.get("status") == "excluded"]
T = [f"{len(rows)} cells; accepted {len(ok)}, excluded {len(ex)}",
     "excluded by reason: " + ", ".join(f"{k}: {sum(r['reason'] == k for r in ex)}" for k in sorted({r['reason'] for r in ex})),
     f"curvature of log-loss vs log-cycle (positive = accelerating): accepted median {np.median([r['loglog_curvature'] for r in ok]):+.3f}, "
     f"excluded median {np.median([r['loglog_curvature'] for r in ex]):+.3f}; excluded with positive curvature {sum(r['loglog_curvature'] > 0 for r in ex)}/{len(ex)}",
     f"fade fraction at last point: accepted median {np.median([r['fade_fraction'] for r in ok]):.3f}, excluded median {np.median([r['fade_fraction'] for r in ex]):.3f}",
     f"Durbin-Watson (accepted): {min(r['durbin_watson'] for r in ok):.2f}-{max(r['durbin_watson'] for r in ok):.2f}, median {np.median([r['durbin_watson'] for r in ok]):.2f}; "
     f"lag-1 autocorrelation median {np.median([r['lag1_autocorr'] for r in ok]):.2f}",
     f"95% interval width, accepted: i.i.d. median {np.median([r['width_iid'] for r in ok]):.3f}, block (length {BLOCK}) median {np.median([r['width_block'] for r in ok]):.3f}; "
     f"ratio block/iid median {np.median([r['width_block'] / r['width_iid'] for r in ok if r['width_iid'] > 0]):.2f}"]
print("\n".join(T))
open(os.path.join(ROOT, "real_cell_table.txt"), "w").write("\n".join(T) + "\n")
