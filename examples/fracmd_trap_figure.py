"""Trap walks and a no-disorder control against the MD, per temperature.

Reads trap_agg.npy (fracmd_trap_aggregate.py). Panels: (a) beta, (b) TAMSD-EAMSD slope difference, (c) EB at the 16 state
points; (d) EAMSD against time for x = 67 at 250 K. MD: points / black line. Solid: quenched Gaussian traps (width 0.6
times the measured one, tuned to EB at 250 K). Dotted: the same walk with no disorder. Dashed: exponential traps with
alpha = kT/E0, started in equilibrium where kT > E0 (finite mean) and fresh otherwise.

    python fracmd_trap_figure.py AGG.npy RUN_DIR_67_T250 OUT_BASE
"""
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from gfckit import figstyle as fs

C_COL = {"67": "#2a78d6", "70": "#eb6834", "75": "#1baf7a"}
STY = [("gauss_q", "-"), ("null", ":"), ("expo_eq", (0, (4, 2)))]


def md_eamsd(comp_dir):
    z = [np.load(f)["eamsd"] for f in sorted(glob.glob(os.path.join(comp_dir, "T250", "r*", "tamsd.npz")))]
    n = min(len(a) for a in z)
    return np.mean([a[:n] for a in z], axis=0)


def main(agg, comp_dir, out):
    A = np.load(agg, allow_pickle=True).item()
    fs.use()
    fig, axes = plt.subplots(2, 2, figsize=(fs.FULL * 0.78, 0.62 * fs.FULL))
    fig.subplots_adjust(left=0.09, right=0.99, top=0.95, bottom=0.2, wspace=0.34, hspace=0.42)
    spec = [("betat", "$\\alpha$", "(a)"), ("diff", "TAMSD $-$ EAMSD slope", "(b)"), ("eb", "EB", "(c)")]
    for ax, (key, lab, tag) in zip(axes.ravel()[:3], spec):
        for comp, col in C_COL.items():
            for t, ls in STY:
                ks = sorted(k for k in A if k[0] == comp and k[2] == t)
                T = np.array([k[1] for k in ks])
                mu = np.array([A[k][key][0] for k in ks])
                sd = np.array([A[k][key][1] for k in ks])
                ax.plot(T, mu, color=col, lw=1.2 if t != "null" else 1.0, ls=ls)
                if t == "gauss_q":
                    ax.fill_between(T, mu - sd, mu + sd, color=col, alpha=0.2, lw=0)
            ks = sorted(k for k in A if k[0] == comp and k[2] == "gauss_q")
            ax.plot([k[1] for k in ks], [A[k]["md"]["betat" if key == "betat" else key] for k in ks], "o", color=col, ms=3.8, mec="white", mew=0.5)
        if key == "diff":
            ax.axhline(0, color=fs.NEUTRAL_LIGHT, lw=0.8, ls=":")
            ax.set_ylim(-0.16, 0.16)
        if key == "eb":
            ax.set_yscale("log")
        ax.set_xlabel("$T$ (K)")
        ax.set_ylabel(lab)
        ax.set_title(tag, loc="left")
        ax.grid(alpha=0.25, lw=0.5)
    ax = axes[1, 1]
    md = md_eamsd(comp_dir)[::50]
    t_ns = np.arange(len(md)) * 0.1
    ax.loglog(t_ns[1:], md[1:], "o", color="k", ms=2.6, label="MD")
    for t, ls in STY:
        k = ("67", 250.0, t)
        e = A[k]["eamsd"]
        ax.loglog(np.arange(len(e))[1:] * 0.1, e[1:], color=C_COL["67"], ls=ls, lw=1.2)
    ax.set_xlabel("$t$ (ns)")
    ax.set_ylabel("EAMSD (Å$^2$)")
    ax.set_title("(d) $x=67$, 250 K", loc="left")
    ax.grid(alpha=0.25, lw=0.5)
    handles = [Line2D([], [], marker="o", ls="", color=fs.NEUTRAL, ms=3.8, label="MD"),
               Line2D([], [], color=fs.NEUTRAL, lw=1.2, label="Gaussian traps, quenched"),
               Line2D([], [], color=fs.NEUTRAL, lw=1.0, ls=":", label="no disorder"),
               Line2D([], [], color=fs.NEUTRAL, lw=1.2, ls=(0, (4, 2)), label="exponential traps, $\\alpha=k_BT/E_0$")]
    handles += [Line2D([], [], marker="s", ls="", color=c, ms=4.2, label=f"$x={x}$") for x, c in C_COL.items()]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=fs.SMALL,
               bbox_to_anchor=(0.5, 0.0), columnspacing=1.0, handlelength=1.8)
    fs.save(fig, out)
    print(f"wrote {out}.pdf/.png")


if __name__ == "__main__":
    main(*sys.argv[1:4])
