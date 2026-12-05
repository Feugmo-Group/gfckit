"""Representative Li trajectories and a path-dimensionality measure.

Representative trajectories matter because a quasi-one-dimensional pathway would change the
exponent of a quenched trap model (2 alpha / (1 + alpha) in one dimension). Per ion, the 250 K trajectory is block-averaged
over 20 ps to remove vibration, and the shape of the path is measured by the asphericity of its gyration tensor,
A = (l1 - (l2 + l3) / 2) / (l1 + l2 + l3): 0 for a compact isotropic path, 1 for a straight line. The MD ions are
compared with annealed trap walks in three dimensions (same calibrated time scale, same cage noise) and with
the same walks confined to one dimension.

    python fracmd_trajectories.py COMP_DIR OUTBASE [MIN_DISP_A=4]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fracmd_trap_models as m  # noqa: E402
from fracmd_tamsd import read_traj  # noqa: E402

BLOCK = 10                       # frames of 2 ps -> 20 ps


def block_avg(X, b=BLOCK):
    n = (X.shape[0] // b) * b
    return X[:n].reshape(n // b, b, *X.shape[1:]).mean(axis=1)


def asphericity(P):
    """P (frames, 3) -> A, Rg^2."""
    d = P - P.mean(axis=0)
    ev = np.sort(np.linalg.eigvalsh(d.T @ d / len(d)))[::-1]
    return (ev[0] - 0.5 * (ev[1] + ev[2])) / ev.sum(), ev.sum()


def metrics(X, min_disp):
    """Per ion (columns of X (frames, ions, 3)): A for ions whose net displacement exceeds min_disp."""
    B = block_avg(X)
    disp = np.linalg.norm(B[-1] - B[0], axis=1)
    keep = np.where(disp >= min_disp)[0]
    A = np.array([asphericity(B[:, i, :])[0] for i in keep])
    return A, keep, disp


def main(run_dir, out, min_disp=4.0):
    comp = {"67": "67", "70": "70", "75": "75"}[os.path.basename(os.path.dirname(os.path.dirname(run_dir.rstrip("/"))))[:2]]
    R, _ = read_traj(os.path.join(run_dir, "traj_long.lammpstrj.gz"))
    R = R - R.mean(axis=1, keepdims=True)
    A, keep, disp = metrics(R, min_disp)
    print(f"x={comp}: {R.shape[1]} ions, {len(keep)} with net displacement >= {min_disp} A; "
          f"asphericity MD: median {np.median(A):.2f}, P10 {np.percentile(A, 10):.2f}, P90 {np.percentile(A, 90):.2f}")
    # model reference at the same state point (T = 250 K), calibrated to the MD amplitude
    z = np.load(os.path.join(run_dir, "tamsd.npz"))
    c, e20 = float(z["eamsd"][1]), float(z["eamsd"][-1])
    r = m.run("annealed", "gauss", comp, 250.0, 1500, scale=0.6, c=c, target=e20 - c, ell=2.5, keep_X=True)
    X3 = r["X"].astype(np.float64)
    rng = np.random.default_rng(5)
    X3 = X3 + rng.normal(0, np.sqrt(c / 6.0), X3.shape)
    A3, _, _ = metrics(X3, min_disp)
    X1 = X3.copy()
    X1[..., 1:] = rng.normal(0, np.sqrt(c / 6.0), X1[..., 1:].shape)      # same cage noise, motion only along x
    A1, _, _ = metrics(X1, min_disp)
    print(f"  3D trap walk (annealed, Gaussian 0.6): median {np.median(A3):.2f}, P10 {np.percentile(A3, 10):.2f}, "
          f"P90 {np.percentile(A3, 90):.2f}  ({len(A3)} walkers)")
    print(f"  same walk confined to a line:          median {np.median(A1):.2f}, P10 {np.percentile(A1, 10):.2f}, "
          f"P90 {np.percentile(A1, 90):.2f}")
    # representative ions: slow, median, fast among the 10th, 50th and 90th percentile of net displacement
    order = np.argsort(disp)
    pick = [order[int(q * (len(order) - 1))] for q in (0.10, 0.50, 0.90)]
    np.savez(out + ".npz", A_md=A, A_3d=A3, A_1d=A1, disp=disp, pick=pick, comp=comp,
             B=block_avg(R)[:, pick, :])
    print("  representative ions (P10, P50, P90 of net displacement):", [f"{disp[i]:.1f} A" for i in pick])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 4.0)
