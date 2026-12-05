"""Drift of k_B T / beta over 250-350 K (the criterion against a constant E0) for the MD and for model walks.

Definition: (max - min) / mean of k_B T / beta over the unsaturated range. beta is the usual estimator
(MSD tiers, last three decades). Models run through the same window and plateau, so a walk with a constant E0 or with no
disorder is calibrated against the same criterion.

    python fracmd_drift_null.py TRAP_AGG.npy      # trap_agg.npy from fracmd_trap_aggregate.py
"""
import sys

import numpy as np

KB = 8.617333e-2   # meV / K
TAGS = [("md", "MD (MSD-tier estimator)"), ("null", "no disorder"), ("gauss_q", "Gaussian 0.6, quenched"),
        ("gauss_a", "Gaussian 0.6, annealed"), ("expo_eq", "exponential, constant E0 (equal start rule)"),
        ("gauss_fresh", "Gaussian 0.6, fresh start")]


def drift(Ts, betas):
    e0 = [KB * T / b for T, b in zip(Ts, betas) if 250 <= T <= 350]
    return (max(e0) - min(e0)) / np.mean(e0) if len(e0) > 1 else np.nan


def main(agg):
    A = np.load(agg, allow_pickle=True).item()
    for comp in ("67", "70", "75"):
        for tag, name in TAGS:
            if tag == "md":
                ks = sorted(k for k in A if k[0] == comp and k[2] == "gauss_q")
                d = drift([k[1] for k in ks], [A[k]["md"]["betat"] for k in ks])
            else:
                ks = sorted(k for k in A if k[0] == comp and k[2] == tag)
                if not ks:
                    continue
                d = drift([k[1] for k in ks], [A[k]["betat"][0] for k in ks])
            print(f"x={comp}  {name:46s} drift {100 * d:5.1f} %")


if __name__ == "__main__":
    main(sys.argv[1])
