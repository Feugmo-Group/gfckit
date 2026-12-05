"""Figures of the per-ion TAMSD, the return probability of the walks and the Gaussian trap distribution.

Per-ion TAMSD at 200 ps, MD against the 250 K walks (fracmd_extra_walks.py).  Return probability of the walks.
Site-energy distributions against a Gaussian (landscape.npz).

    python fracmd_extra_figures.py extra_walks.npy OUTDIR
"""
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from gfckit import figstyle as fs

HERE = os.path.dirname(os.path.abspath(__file__))
FR = os.path.join(HERE, "..", "data", "fracmd")
COMPS = {"67": "67Li2S-33P2S5", "70": "70Li2S-30P2S5", "75": "75Li2S-25P2S5"}
COL = {"67": "#2a78d6", "70": "#eb6834", "75": "#1baf7a"}
LAGS = (2.0, 20.0, 200.0, 2000.0, 10000.0)


def md_m200(c):
    z = [np.load(f)["tamsd"] for f in sorted(glob.glob(os.path.join(FR, COMPS[c], "T250", "r*", "per_atom_mobility.npz")))]
    return np.concatenate(z), len(z)


def pool(res, c, model, sc):
    sel = [r for r in res if r["comp"] == c and r["model"] == model and abs(r["scale"] - sc) < 1e-9]
    return sel


def cdf(ax, x, **kw):
    x = np.sort(x / np.median(x))
    ax.plot(np.log10(x), np.arange(1, len(x) + 1) / len(x), **kw)


def fig_mobility(res, out):
    fs.use()
    fig, axes = plt.subplots(1, 3, figsize=(fs.FULL, 0.36 * fs.FULL), sharey=True)
    for ax, c in zip(axes, COMPS):
        md, nrep = md_m200(c)
        q = np.percentile(md, [10, 90]); txt = [f"MD {q[1] / q[0]:.1f}"]
        cdf(ax, md, color="k", lw=1.4, label="MD")
        for model, sc, ls, lab in (("quenched", 0.6, "-", "Gaussian, quenched"), ("annealed", 0.6, "--", "Gaussian, annealed"),
                                   ("annealed", 0.0, ":", "no disorder")):
            sel = pool(res, c, model, sc)
            x = np.concatenate([r["m200"] / np.median(r["m200"]) for r in sel])
            cdf(ax, x, color=COL[c], ls=ls, lw=1.2, label=lab)
            qq = np.percentile(x, [10, 90]); txt.append(f"{lab.split(', ')[-1] if ',' in lab else lab} {qq[1] / qq[0]:.1f}")
        ax.set_title(f"$x={c}$")
        ax.set_xlabel("$\\log_{10}$ (TAMSD(200 ps) / median)")
        ax.text(0.04, 0.96, "P90/P10:\n" + "\n".join(txt), transform=ax.transAxes, va="top", fontsize=5.8)
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("cumulative fraction of ions")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=fs.SMALL)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fs.save(fig, out)


def fig_return(res, out):
    fs.use()
    fig, axes = plt.subplots(1, 3, figsize=(fs.FULL, 0.34 * fs.FULL), sharey=True)
    for ax, c in zip(axes, COMPS):
        for model, sc, ls, lab in (("quenched", 0.6, "-", "Gaussian, quenched"), ("annealed", 0.6, "--", "Gaussian, annealed"),
                                   ("annealed", 0.0, ":", "no disorder")):
            R = np.array([r["ret"] for r in pool(res, c, model, sc)])
            ax.semilogx(LAGS, R.mean(axis=0), ls, color=COL[c], marker="o", ms=2.5, lw=1.1, label=lab)
            ax.fill_between(LAGS, R.min(axis=0), R.max(axis=0), color=COL[c], alpha=0.18, lw=0)
        ax.set_title(f"$x={c}$")
        ax.set_xlabel("lag (ps)")
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("return probability $R(\\tau)$")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=fs.SMALL)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fs.save(fig, out)


def fig_gauss(out):
    fs.use()
    fig, (a, b) = plt.subplots(1, 2, figsize=(fs.FULL, 0.40 * fs.FULL))
    zs = np.linspace(-4, 4, 200)
    a.plot(zs, stats.norm.pdf(zs), "k", lw=1.0, label="Gaussian")
    info = []
    for c in COMPS:
        e = np.load(os.path.join(FR, "landscape", COMPS[c], "landscape.npz"))["site_energies_meV"]
        z = (e - e.mean()) / e.std()
        h, edges = np.histogram(z, bins=45, range=(-4, 4), density=True)
        a.step(0.5 * (edges[1:] + edges[:-1]), h, where="mid", color=COL[c], lw=1.1, label=f"$x={c}$")
        osm, osr = stats.probplot(z, dist="norm", fit=False)
        b.plot(osm, osr, ".", color=COL[c], ms=1.6, label=f"$x={c}$")
        info.append((c, e.std(), stats.skew(e), stats.kurtosis(e), len(e)))
    b.plot([-4, 4], [-4, 4], "k", lw=0.8)
    a.set_yscale("log"); a.set_ylim(1e-4, 1)
    a.set_xlabel("$(E-\\langle E\\rangle)/\\sigma$"); a.set_ylabel("probability density")
    b.set_xlabel("Gaussian quantile"); b.set_ylabel("site-energy quantile ($\\sigma$)")
    a.set_title("(a)", loc="left"); b.set_title("(b)", loc="left")
    a.legend(frameon=False, fontsize=fs.SMALL); a.grid(alpha=0.25, lw=0.5); b.grid(alpha=0.25, lw=0.5)
    fig.tight_layout()
    fs.save(fig, out)
    for c, sd, sk, ku, n in info:
        print(f"x={c}: n={n} sd {sd:.1f} meV skew {sk:.2f} excess kurtosis {ku:.2f}")


if __name__ == "__main__":
    res = list(np.load(sys.argv[1], allow_pickle=True))
    o = sys.argv[2]
    fig_mobility(res, os.path.join(o, "fracmd_si_mobility"))
    fig_return(res, os.path.join(o, "fracmd_si_return"))
    fig_gauss(os.path.join(o, "fracmd_si_gauss"))
