"""Supplementary material assets: width-scan figure and the full state-point table.

    python fracmd_si_assets.py DIR OUTDIR

DIR holds trap_agg.npy and trap_width_ell2p5.log. Writes
OUTDIR/fracmd_si_width.{pdf,png} and OUTDIR/si_table_states.tex (every state point, three seeds).
"""
import os
import re
import sys

import matplotlib.pyplot as plt
import numpy as np

from gfckit import figstyle as fs

LINE = re.compile(r"x(\d+) (\d+) (anne|quen) s=([\d.]+) \| beta ([\d.]+)/([\d.]+) \| dslope ([-+\d.]+)/([-+\d.]+) \| "
                  r"EB ([\d.]+)/([\d.]+) \| P90/P10 ([\d.]+)")


def width_figure(d, out):
    rows = [LINE.match(s) for s in open(os.path.join(d, "trap_width_ell2p5.log"))]
    rows = [m.groups() for m in rows if m]
    fs.use()
    fig, axes = plt.subplots(1, 3, figsize=(fs.FULL, 0.34 * fs.FULL), sharey=False)
    for ax, comp in zip(axes, ("67", "70", "75")):
        for T, ls in ((250, "-"), (300, "--")):
            for kind, col, lab in (("anne", fs.BLUE if hasattr(fs, "BLUE") else "C0", "annealed"),
                                   ("quen", fs.RED if hasattr(fs, "RED") else "C3", "quenched")):
                sel = [r for r in rows if r[0] == comp and int(r[1]) == T and r[2] == kind]
                s = [float(r[3]) for r in sel]
                ax.plot(s, [float(r[9]) for r in sel], ls, color=col, marker="o", ms=2.5, lw=1.0)
            md = float(sel[0][8])
            ax.axhline(md, color="0.35", lw=0.6, ls=ls if T == 300 else "-")
        ax.set_title(f"$x={comp}$")
        ax.set_xlabel("width scale $s$")
    axes[0].set_ylabel("EB")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=c, ls=l, marker="o", ms=2.5, lw=1.0, label=f"{lab}, {T} K")
          for T, l in ((250, "-"), (300, "--")) for lab, c in (("annealed", fs.BLUE if hasattr(fs, "BLUE") else "C0"),
                                                                ("quenched", fs.RED if hasattr(fs, "RED") else "C3"))]
    axes[0].legend(handles=hs, frameon=False, fontsize=5.5, loc="upper left")
    fig.text(0.5, 0.0, "width scale $s$ is the fraction of the measured $\\sigma$", ha="center", va="bottom", fontsize=6)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fs.save(fig, out)


def f2(x, n=3):
    return f"{x:.{n}f}"


def table(d, out):
    A = np.load(os.path.join(d, "trap_agg.npy"), allow_pickle=True).item()
    keys = sorted({(k[0], k[1]) for k in A})
    lines = [r"\begin{tabular}{@{}rr rrr rrr rrr@{}}", r"\hline\hline",
             r" & & \multicolumn{3}{c}{$\alpha$ (MSD-tier estimator)} & \multicolumn{3}{c}{TAMSD$-$EAMSD slope} & \multicolumn{3}{c}{EB} \\",
             r"$x$ & $T$ (K) & MD & Gauss. & no dis. & MD & Gauss. & no dis. & MD & Gauss. & no dis. \\", r"\hline"]
    for c, T in keys:
        g, n = A[(c, T, "gauss_q")], A.get((c, T, "null"))
        md = g["md"]
        cell = lambda e, k, nd=3: f2(e[k][0], nd) if e else "--"
        lines.append(f"{c} & {int(T)} & {f2(md['betat'], 2)} & {cell(g, 'betat', 2)} & {cell(n, 'betat', 2)} & "
                     f"{md['diff']:+.3f} & {g['diff'][0]:+.3f} & {(n['diff'][0] if n else float('nan')):+.3f} & "
                     f"{f2(md['eb'], 2)} & {f2(g['eb'][0], 2)} & {cell(n, 'eb', 2)} \\\\")
    lines += [r"\hline\hline", r"\end{tabular}"]
    open(out, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    d, o = sys.argv[1:3]
    os.makedirs(o, exist_ok=True)
    width_figure(d, os.path.join(o, "fracmd_si_width"))
    table(d, os.path.join(o, "si_table_states.tex"))
