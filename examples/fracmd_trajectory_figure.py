"""Figure: representative 250 K Li trajectories and the path-shape comparison.

    python fracmd_trajectory_figure.py RUN_DIR TRAJ_NPZ OUT_BASE
Panels (a)-(c): block-averaged (20 ps) paths of the ions at the 50th, 90th and 99th percentile of net displacement
over 20 ns, coloured by time. Panel (d): cumulative distribution of the path asphericity of ions that moved at least
4 A, MD against annealed 3D trap walks and the same walks confined to a line.
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

import fracmd_trajectories as jt
from fracmd_tamsd import read_traj
from gfckit import figstyle as fs


def main(run_dir, npz, out):
    R, _ = read_traj(os.path.join(run_dir, "traj_long.lammpstrj.gz"))
    R = R - R.mean(axis=1, keepdims=True)
    B = jt.block_avg(R)
    disp = np.linalg.norm(B[-1] - B[0], axis=1)
    order = np.argsort(disp)
    picks = [order[int(q * (len(order) - 1))] for q in (0.50, 0.90, 0.99)]
    z = np.load(npz, allow_pickle=True)
    fs.use()
    fig = plt.figure(figsize=(fs.FULL, 0.62 * fs.FULL))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.85], hspace=0.55, wspace=0.05)
    t = np.arange(B.shape[0]) * 0.02
    for k, (i, tag, q) in enumerate(zip(picks, "abc", (50, 90, 99))):
        ax = fig.add_subplot(gs[0, k], projection="3d")
        P = B[:, i, :]
        P = P - P[0]
        for a in range(len(P) - 1):
            ax.plot(P[a:a + 2, 0], P[a:a + 2, 1], P[a:a + 2, 2], color=plt.cm.viridis(a / len(P)), lw=1.0)
        ax.set_title(f"({tag}) P{q}: net {disp[i]:.1f} \\AA".replace("\\AA", "Å"), loc="left", fontsize=fs.SMALL)
        ax.tick_params(labelsize=fs.SMALL - 1, pad=-2)
        ax.set_xlabel("x (Å)", fontsize=fs.SMALL - 1, labelpad=-6)
        ax.set_ylabel("y (Å)", fontsize=fs.SMALL - 1, labelpad=-6)
        ax.set_zlabel("z (Å)", fontsize=fs.SMALL - 1, labelpad=-6)
        lim = max(np.abs(P).max(), 2.0)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)
    ax = fig.add_subplot(gs[1, :])
    for key, lab, col, ls in (("A_md", "MD, 250 K", "#2a78d6", "-"), ("A_3d", "3D trap walk", fs.NEUTRAL, "--"),
                              ("A_1d", "walk confined to a line", fs.NEUTRAL_LIGHT, ":")):
        a = np.sort(z[key])
        ax.plot(a, np.arange(1, len(a) + 1) / len(a), color=col, ls=ls, lw=1.6, label=lab)
    ax.set_xlabel("asphericity of the path, $A$ (0 compact, 1 a straight line)")
    ax.set_ylabel("cumulative fraction")
    ax.set_xlim(0.2, 1.01)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=fs.SMALL, loc="upper left")
    ax.set_title("(d) ions that moved at least 4 Å in 20 ns", loc="left")
    fs.save(fig, out)
    print(f"wrote {out}.pdf/.png")


if __name__ == "__main__":
    main(*sys.argv[1:4])
