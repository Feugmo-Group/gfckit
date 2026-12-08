"""Tempered-kernel recovery with matched convolution histories (figure).

Reads the results of mk_multicondition.py (loss_surfaces.npz, profiles.npz, noise_study.npy)
and writes figures/tempered_recovery.{pdf,png}.  Set GFCKIT_FIGURE_DIR to copy the files elsewhere.
"""
import os
import numpy as np
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt

from gfckit.kernels import tempered_powerlaw_kernel
from gfckit.plotting import TEXTWIDTH_IN, use_paper_style, panel_label, save_paper_figure, mirror_figure

jax.config.update("jax_enable_x64", True)
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(HERE, "data", "synthetic", "memory_kernel")
ALPHA, LAM = 0.5, 0.5

CFG = [("C1 (baseline)", "1 cond., 600", "C0", "o", "-"),
       ("C1 (same internal-time span as C4)", "1 cond., 1400", "C2", "s", "--"),
       ("C1 (same sample count as C4)", "1 cond., 2400", "C4", "^", "-."),
       ("C4", r"4 cond., $4\times600$", "C3", "D", ":")]


def main():
    use_paper_style()
    surf = np.load(os.path.join(D, "loss_surfaces.npz"))
    prof = np.load(os.path.join(D, "profiles.npz"))
    noise = np.load(os.path.join(D, "noise_study.npy"), allow_pickle=True)[0]
    fig, ax = plt.subplots(2, 3, figsize=(TEXTWIDTH_IN, 5.1))
    a, l = surf["alpha"], surf["lam"]

    # (a, b) loss surfaces, one clean condition -------------------------------
    vmin, vmax = -9, 0
    for k, (key, ttl) in enumerate((("C1_trunc", "250 lags"), ("C1_full", "full history"))):
        S = np.log10(np.maximum(surf[key], 1e-12))
        cs = ax[0, k].contourf(l, a, S, levels=np.linspace(-9 if k else -4, 0 if k else -1, 14), cmap="viridis_r", extend="both")
        ax[0, k].plot([LAM], [ALPHA], "w+", ms=8, mew=1.6)
        i = np.unravel_index(np.argmin(surf[key]), S.shape)
        ax[0, k].plot([l[i[1]]], [a[i[0]]], "rx", ms=6, mew=1.4)
        ax[0, k].set(xlabel=r"$\lambda$ (model units$^{-1}$)", ylabel=r"$\alpha$" if k == 0 else "")
        ax[0, k].set_title(ttl, fontsize=7, loc="right")
        cb = fig.colorbar(cs, ax=ax[0, k], pad=0.02)
        cb.set_label(r"$\log_{10}$ loss", fontsize=7)
        cb.ax.tick_params(labelsize=6)
        panel_label(ax[0, k], "(a)" if k == 0 else "(b)")
    ax[0, 0].text(0.04, 0.05, "+ truth  × min.", transform=ax[0, 0].transAxes, fontsize=6, color="w")

    # (c) profile over alpha and lambda ----------------------------------------
    for key, lab, c, ls in (("C1_full", "1 cond., full history", "C0", "-"), ("C4_full", "4 cond., full history", "C3", "-"),
                            ("C1_trunc", "1 cond., 250 lags", "C0", "--"), ("C4_trunc", "4 cond., 250 lags", "C3", "--")):
        ax[0, 2].semilogy(prof["alpha"], np.maximum(prof[f"{key}_alpha"], 1e-30), c=c, ls=ls, lw=1.2, label=lab)
    ax[0, 2].axvline(ALPHA, color="0.5", lw=0.8, ls=":")
    ax[0, 2].set(xlabel=r"$\alpha$", ylabel=r"loss minimized over $\lambda$", ylim=(1e-30, 1e0))
    ax[0, 2].legend(fontsize=5.8, loc="center right")
    panel_label(ax[0, 2], "(c)")

    # (d, e) noise: errors in alpha and lambda (weak form), RMS over realizations ----------------
    lev = np.array([0.0, 0.01, 0.03, 0.05, 0.08])
    for j, (par, tr, lab) in enumerate(((0, ALPHA, r"RMS error in $\alpha$"), (1, LAM, r"RMS error in $\lambda$"))):
        axx = ax[1, j]
        for name, ttl, c, mk, ls in CFG:
            y = [np.sqrt(np.mean((noise[(name, nz)][:, 2 + par] - tr) ** 2)) for nz in lev]
            axx.plot(lev * 100, np.maximum(y, 1e-5), marker=mk, ls=ls, color=c, ms=3.5, lw=1.1, label=ttl)
        if par == 0:
            ys = [np.sqrt(np.mean((noise[("C1 (baseline)", nz)][:, 0] - tr) ** 2)) for nz in lev]
            axx.plot(lev * 100, np.maximum(ys, 1e-5), color="0.5", ls=(0, (1, 1)), lw=1.0, label="operator form, 1 cond.")
        axx.set_yscale("log")
        axx.set(xlabel="measurement noise (%)", ylabel=lab)
        axx.grid(True, which="both", alpha=0.3)
        panel_label(axx, "(d)" if par == 0 else "(e)")
    ax[1, 0].legend(fontsize=5.2, loc="lower right", handlelength=1.2, borderpad=0.3, labelspacing=0.25)

    # (f) recovered tempered kernel M_{alpha,lambda} at 5% noise (first realization, 1 condition) ----------------
    tau = jnp.linspace(0.05, 6.0, 300)
    fit = noise[("C1 (baseline)", 0.05)][0]
    ax[1, 2].plot(np.asarray(tau), np.asarray(tempered_powerlaw_kernel(tau, ALPHA, LAM)), "k-", lw=2.2, alpha=0.45,
                  label=rf"true ($\alpha={ALPHA:g}$, $\lambda={LAM:g}$)")
    ax[1, 2].plot(np.asarray(tau), np.asarray(tempered_powerlaw_kernel(tau, fit[2], fit[3])), "C1--", lw=1.3,
                  label="recovered, integral form, 5% noise")
    ax[1, 2].set(xlabel=r"lag $\tau$ (model units)", ylabel=r"memory kernel $M_{\alpha,\lambda}(\tau)$", yscale="log")
    ax[1, 2].legend(fontsize=5.8, loc="lower left")
    ax[1, 2].grid(True, which="both", alpha=0.3)
    panel_label(ax[1, 2], "(f)")

    fig.tight_layout(w_pad=1.0, h_pad=1.2)
    out = save_paper_figure(fig, os.path.join(HERE, "figures", "tempered_recovery.png"))
    plt.close(fig)
    mirror_figure(out, os.environ.get("GFCKIT_FIGURE_DIR"))
    print("wrote", out)


if __name__ == "__main__":
    main()
