"""Test 3 figure: waiting-time distribution, tail exponent by half of the record, and mean waiting time against window.

    python fracmd_wait_figure.py DIR OUT_BASE        # DIR holds x67.npz, x70.npz, x75.npz from fracmd_wait_halves.py

(a) survival function of the waiting times, x = 67; the dashed line has slope -1 (tail exponent 1, the edge of a divergent mean).
(b) Hill tail exponent above the 90th percentile of the whole record: filled, whole record; open, first and second half in time (joined).
(c) mean waiting time of the residences completed within a window W, against W, x = 67.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from gfckit import figstyle as fs

DCS = (1.5, 2.0, 2.5, 3.0)
COMP = [("x67", "67", "#2a78d6", "o"), ("x70", "70", "#eb6834", "s"), ("x75", "75", "#1baf7a", "^")]
DCOL = ["#4a90d9", "#2a60a8", "#1a3a70", "#0c1f45"]


def hill(tau, tmin):
    x = tau[tau >= tmin]
    return len(x) / np.sum(np.log(x / tmin)) if len(x) >= 50 else np.nan


def table(d, out):
    """Hill exponent and mean waiting time, whole record and halves in time, for every glass and threshold."""
    lines = [r"\begin{tabular}{@{}llrcccccccccc@{}}", r"\hline\hline",
             r"$x$ & $d_c$ (\AA) & $n$ & \multicolumn{3}{c}{Hill exponent} & \multicolumn{3}{c}{mean $\tau$ (ps)} & \multicolumn{4}{c}{mean $\tau$ within window $W$ (ps)} \\",
             r" & & & whole & 1st & 2nd & 1st & 2nd & ratio$^a$ & 2.5 & 5 & 10 & 19.8~ns \\", r"\hline"]
    for k, lab, *_ in COMP:
        z = np.load(os.path.join(d, f"{k}.npz")); nf = int(z["nf"]); T = nf * 2.0
        for i, dc in enumerate(DCS):
            e, tau = z[f"ends_{dc}"], z[f"tau_{dc}"]; tmin = np.percentile(tau, 90)
            a_all, a1, a2 = hill(tau, tmin), hill(tau[e < nf / 2], tmin), hill(tau[e >= nf / 2], tmin)
            cap = T / 4
            m1, m2 = tau[e < nf / 2].mean(), tau[e >= nf / 2].mean()
            c1, c2 = tau[(e < nf / 2) & (tau <= cap)].mean(), tau[(e >= nf / 2) & (tau <= cap)].mean()
            wm = [tau[e < W / 2.0].mean() for W in T * np.array([1/8, 1/4, 1/2, 1.0])]
            lines.append(f"{lab if i == 0 else ''} & {dc} & {len(tau)} & {a_all:.2f} & {a1:.2f} & {a2:.2f} & {m1:.0f} & {m2:.0f} & {c2 / c1:.2f} & "
                         + " & ".join(f"{m:.0f}" for m in wm) + r" \\")
        if k != COMP[-1][0]:
            lines.append(r"\hline")
    lines += [r"\hline\hline", r"\end{tabular}"]
    open(out, "w").write("\n".join(lines) + "\n")


def main(d, out):
    fs.use()
    fig, axes = plt.subplots(1, 3, figsize=(fs.FULL * 1.0, 0.36 * fs.FULL))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.9, bottom=0.27, wspace=0.34)
    a, b, c = axes
    D = {k: np.load(os.path.join(d, f"{k}.npz")) for k, *_ in COMP}
    nf = int(D["x67"]["nf"]); T = nf * 2.0
    # (a) survival function, x = 67
    for dc, col in zip(DCS, DCOL):
        t = np.sort(D["x67"][f"tau_{dc}"]); s = 1 - np.arange(1, len(t) + 1) / len(t)
        keep = s > 0
        a.loglog(t[keep][::max(1, len(t) // 400)], s[keep][::max(1, len(t) // 400)], color=col, lw=1.1, label=f"{dc} Å")
    tt = np.array([300.0, 6000.0]); a.loglog(tt, 0.05 * (tt / 300.0) ** -1.0, "k--", lw=0.9)
    a.text(350, 0.0035, "dashed: slope $-1$", fontsize=fs.SMALL)
    a.set_xlabel(r"waiting time $\tau$ (ps)"); a.set_ylabel(r"survival $P(\tau'>\tau)$"); a.set_title("(a) $x=67$", loc="left")
    a.legend(title="$d_c$", frameon=False, fontsize=fs.SMALL, loc="lower left")
    # (b) Hill exponent: whole record and halves
    xs = np.arange(len(DCS))
    for (k, lab, col, mk), off in zip(COMP, (-0.18, 0.0, 0.18)):
        al, a1, a2 = [], [], []
        for dc in DCS:
            e, tau = D[k][f"ends_{dc}"], D[k][f"tau_{dc}"]; tmin = np.percentile(tau, 90)
            al.append(hill(tau, tmin)); a1.append(hill(tau[e < nf / 2], tmin)); a2.append(hill(tau[e >= nf / 2], tmin))
        b.plot(xs + off, al, mk, color=col, ms=5, mec="white", mew=0.5)
        b.plot(xs + off, a1, mk, color=col, ms=4.5, mfc="none", mew=0.9, alpha=0.9)
        b.plot(xs + off, a2, mk, color=col, ms=4.5, mfc="none", mew=0.9, alpha=0.9)
        b.vlines(xs + off, a2, a1, color=col, lw=0.8, alpha=0.6)
    b.axhline(1.0, color="k", ls="--", lw=0.9); b.set_xticks(xs); b.set_xticklabels([f"{dc}" for dc in DCS])
    b.set_xlabel(r"threshold $d_c$ (Å)".replace("\\u00c5", "Å")); b.set_ylabel("Hill tail exponent"); b.set_title("(b)", loc="left")
    # (c) mean against window, x = 67
    Ws = T * np.array([1/16, 1/8, 1/4, 1/2, 1.0])
    for dc, col in zip(DCS, DCOL):
        e, tau = D["x67"][f"ends_{dc}"], D["x67"][f"tau_{dc}"]
        m = [tau[e < W / 2.0].mean() for W in Ws]
        c.loglog(Ws / 1000, m, "o-", color=col, ms=3.5, lw=1.1)
    c.set_xlabel("observation window $W$ (ns)"); c.set_ylabel(r"mean $\tau$ in window (ps)"); c.set_title("(c) $x=67$", loc="left"); c.set_xticks([1.25, 2.5, 5, 10, 19.8]); c.set_xticklabels(["1.2", "2.5", "5", "10", "20"]); c.minorticks_off()
    for ax in axes:
        ax.grid(alpha=0.25, lw=0.5)
    handles = [Line2D([], [], marker=mk, ls="", color=col, ms=4.5, label=f"$x={lab}$") for _, lab, col, mk in COMP]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=fs.SMALL, bbox_to_anchor=(0.66, 0.0))
    fs.save(fig, out); print(f"wrote {out}.pdf/.png")
    table(d, os.path.join(os.path.dirname(out), "si_table_wait.tex"))


if __name__ == "__main__":
    main(*sys.argv[1:3])
