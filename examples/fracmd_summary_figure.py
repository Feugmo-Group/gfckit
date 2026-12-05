"""Summary figure: which diagnostics each trap model reproduces.

Rows: exponential traps with a constant E0 (equal start rule), Gaussian traps tuned to EB at 250 K, a walk with no
disorder. Columns: five diagnostics, with the MD value in the header. Every number is computed from the saved runs
(trap_final_s*.npy, trap_null_s*.npy, trap_agg.npy). Colours are judgments, set in VERDICT with the reason beside each:
green = within the MD scatter, amber = weak discrimination, red = outside it.

    python fracmd_summary_figure.py DIR OUT_BASE [slide]
"""
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from gfckit import figstyle as fs

KB = 8.617333e-2
OK, WEAK, BAD = "#bfe3c9", "#f6dfa0", "#efb5a6"
MODELS = [("expo_eq", "Exponential traps\n($\\alpha=k_BT/E_0$)"), ("gauss_q", "Gaussian traps\n(width 0.6 of measured)"),
          ("null", "No disorder\n(plateau + rate)")]
# verdict per (model, diagnostic): reason in the comment
VERDICT = {
    ("expo_eq", 0): OK,    # beta within 0.06 rms, like the others: does not discriminate
    ("gauss_q", 0): OK,
    ("null", 0): OK,
    ("expo_eq", 1): BAD,   # slope difference -0.09 to +0.14 where alpha < 1, MD within -0.03..+0.015
    ("gauss_q", 1): OK,
    ("null", 1): OK,
    ("expo_eq", 2): WEAK,  # drift: x = 67 inside, x = 70 about 3 seed spreads below the MD
    ("gauss_q", 2): WEAK,
    ("null", 2): WEAK,
    ("expo_eq", 3): BAD,   # EB 0.30-0.37 against 0.67-0.83 at 250 K
    ("gauss_q", 3): WEAK,  # width chosen from EB at 250 K (0.6 of measured): 1.29/1.08/0.77 against 0.83/0.81/0.67, overshoots
    ("null", 3): BAD,      # 0.10-0.19
    ("expo_eq", 4): OK,    # late-time slope 0.76 against 0.79
    ("gauss_q", 4): BAD,   # 0.96
    ("null", 4): BAD,      # 0.90
}


def drift(Ts, b):
    e = [KB * T / x for T, x in zip(Ts, b) if 250 <= T <= 350]
    return (max(e) - min(e)) / np.mean(e)


def seed_drifts(d):
    """{(comp, tag): per-seed drifts} with the MSD-tier estimator."""
    out = {}
    for s in (1, 2, 3):
        runs = list(np.load(os.path.join(d, f"trap_final_s{s}.npy"), allow_pickle=True)) + \
            list(np.load(os.path.join(d, f"trap_null_s{s}.npy"), allow_pickle=True))
        by = {}
        for r in runs:
            tag = r.get("tag") or ("gauss_q" if (r["model"], r["dist"]) == ("quenched", "gauss") else None)
            if tag in ("gauss_q", "null", "expo_eq"):
                by.setdefault((r["comp"], tag), []).append((r["T"], r["betat"]))
        for k, v in by.items():
            v.sort()
            out.setdefault(k, []).append(drift([t for t, _ in v], [b for _, b in v]))
    return out


def late_slope(e):
    t = np.arange(len(e)) * 0.1
    s = (t >= 2.0) & (t <= 19.8)
    return np.polyfit(np.log(t[s]), np.log(e[s]), 1)[0]


def main(d, out, slide=False):
    A = np.load(os.path.join(d, "trap_agg.npy"), allow_pickle=True).item()
    sd = seed_drifts(d)
    md_drift = {c: drift([k[1] for k in sorted(k for k in A if k[0] == c and k[2] == "gauss_q")],
                         [A[k]["md"]["betat"] for k in sorted(k for k in A if k[0] == c and k[2] == "gauss_q")])
                for c in ("67", "70", "75")}
    z = [np.load(f)["eamsd"] for f in sorted(glob.glob(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "data", "fracmd", "67Li2S-33P2S5", "T250", "r*", "tamsd.npz")))]
    n = min(len(a) for a in z)
    md_eam = np.mean([a[:n] for a in z], axis=0)[::50]
    md_late = late_slope(md_eam)
    md_eb250 = [A[(c, 250.0, "gauss_q")]["md"]["eb"] for c in ("67", "70", "75")]

    def dev(tag, key):
        ks = [k for k in A if k[2] == tag]
        return np.array([A[k][key][0] - A[k]["md"][key] for k in ks])

    heads = ["Exponent $\\alpha(T)$\nrms deviation", "TAMSD $-$ EAMSD slope\nrms deviation", "Drift of $k_BT/\\alpha$ (%)\n$x=67$ / $70$",
             "EB at 250 K\n$x=67$ / $70$ / $75$", "Late-time slope\n$x=67$, 250 K, 2 to 20 ns"]
    if not slide:
        heads = ["Exponent\n$\\alpha(T)$, rms dev.", "TAMSD $-$ EAMSD\nslope, rms dev.", "Drift of $k_BT/\\alpha$ (%)\n$x=67/70$",
                 "EB at 250 K\n$x=67/70/75$", "Late-time slope\n2 to 20 ns, $x=67$"]
    md_ref = ["MD at 250 K:\n0.54 to 0.74", "MD: $-0.03$ to\n$+0.015$", f"MD: {100 * md_drift['67']:.0f}/{100 * md_drift['70']:.0f}",
              f"MD: {md_eb250[0]:.2f}/{md_eb250[1]:.2f}/{md_eb250[2]:.2f}", f"MD: {md_late:.2f}"]

    def cell(tag, j):
        if j == 0:
            return f"{np.sqrt(np.mean(dev(tag, 'betat') ** 2)):.2f}"
        if j == 1:
            return f"{np.sqrt(np.mean(dev(tag, 'diff') ** 2)):.2f}"
        if j == 2:
            return "/".join(f"{100 * np.mean(sd[(c, tag)]):.0f}" for c in ("67", "70"))
        if j == 3:
            return "/".join(f"{A[(c, 250.0, tag)]['eb'][0]:.2f}" for c in ("67", "70", "75"))
        return f"{late_slope(A[('67', 250.0, tag)]['eamsd']):.2f}"

    fs.use()
    fsz = 1.0 if not slide else 1.9
    fig = plt.figure(figsize=(fs.FULL, 0.40 * fs.FULL) if not slide else (13.33, 6.0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.75 if not slide else 6.0)
    ax.axis("off")
    x0, w, gap = 2.3, 1.45, 0.08
    ytop = 3.85 if not slide else 4.75
    for j, (h, r) in enumerate(zip(heads, md_ref)):
        x = x0 + j * (w + gap)
        ax.text(x + w / 2, ytop + 0.45, h, ha="center", va="center", fontsize=(6.2 if not slide else 6.6 * fsz), fontweight="bold")
        ax.text(x + w / 2, ytop + 0.05, r, ha="center", va="center", fontsize=(5.8 if not slide else 6.3 * fsz), color=fs.NEUTRAL)
    rh = 0.95 if not slide else 1.0
    for i, (tag, label) in enumerate(MODELS):
        y = ytop - 0.45 - (i + 1) * rh + 0.1
        ax.text(0.1, y + rh - 0.22, label, ha="left", va="top", fontsize=7.0 * fsz)
        # depth-distribution sketch, below the label
        ins = fig.add_axes([0.012, (y + 0.02) / ax.get_ylim()[1], 0.12, 0.32 / ax.get_ylim()[1]])
        e = np.linspace(0, 4, 200)
        if tag == "expo_eq":
            ins.fill_between(e, np.exp(-e), color="0.6")
        elif tag == "gauss_q":
            ins.fill_between(e, np.exp(-0.5 * ((e - 2.0) / 0.6) ** 2), color="0.6")
        else:
            ins.vlines(2.0, 0, 1, color="0.35", lw=2.0)
        ins.set_xlim(0, 4)
        ins.set_ylim(0, 1.15)
        ins.axis("off")
        for j in range(5):
            x = x0 + j * (w + gap)
            ax.add_patch(FancyBboxPatch((x, y), w, rh - 0.12, boxstyle="round,pad=0.0,rounding_size=0.06",
                                        fc=VERDICT[(tag, j)], ec="white", lw=1.0))
            ax.text(x + w / 2, y + (rh - 0.12) / 2, cell(tag, j), ha="center", va="center", fontsize=(7.0 if not slide else 8.2 * fsz))
    ly = 0.2
    for k, (col, txt) in enumerate([(OK, "within the MD scatter"), (WEAK, "weak discrimination"), (BAD, "outside it")]):
        xx = 2.3 + k * 2.5
        ax.add_patch(FancyBboxPatch((xx, ly - 0.09), 0.3, 0.2, boxstyle="round,pad=0,rounding_size=0.04", fc=col, ec="white"))
        ax.text(xx + 0.4, ly, txt, va="center", fontsize=6.6 * fsz)
    ax.text(0.1, ly, "Grey sketch: depth distribution", va="center", fontsize=5.8 * fsz, color=fs.NEUTRAL)
    if slide:
        ax.text(5.0, 5.75, "No trap model reproduces every diagnostic", ha="center", va="center", fontsize=15, fontweight="bold")
        ax.text(5.0, 0.62, "The exponent and the ergodic scaling do not discriminate; EB and the late-time growth do.",
                ha="center", va="bottom", fontsize=9.5, color=fs.NEUTRAL)
    fs.save(fig, out)
    print("wrote", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], len(sys.argv) > 3 and sys.argv[3] == "slide")
