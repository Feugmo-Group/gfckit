"""Waiting times of the Li residences with the time of each completed residence kept.

fracmd_waiting_times.py pools the waiting times ion by ion and splits that list in half, so its two halves are two sets of
ions. This script keeps the frame at which each residence ended, so the record can be split in time.

    python fracmd_wait_halves.py TRAJ_LONG.lammpstrj.gz OUT.npz

Writes ends_<d_c> (frame index at which the residence ended) and tau_<d_c> (waiting time, ps) for d_c = 1.5, 2.0, 2.5, 3.0 A,
with the same residence rule as fracmd_waiting_times.waiting_times (first residence of each ion dropped, anchor reset at each jump).
"""
import sys

import numpy as np

import fracmd_waiting_times as w

DCS = (1.5, 2.0, 2.5, 3.0)


def main(path, out):
    R = w.read_traj(path)
    nf, na, _ = R.shape
    res = {"nf": nf, "na": na}
    for dc in DCS:
        ends, taus = [], []
        for a in range(na):
            x = R[:, a, :]
            last, anchor, t0 = 0, x[0], 1
            while t0 < nf:
                idx = np.nonzero(((x[t0:] - anchor) ** 2).sum(axis=1) > dc * dc)[0]
                if len(idx) == 0:
                    break
                t = t0 + idx[0]
                if last > 0:
                    ends.append(t)
                    taus.append(t - last)
                last, anchor, t0 = t, x[t], t + 1
        res[f"ends_{dc}"] = np.array(ends)
        res[f"tau_{dc}"] = np.array(taus, float) * w.DT_PS
        print(dc, len(taus), flush=True)
    np.savez(out, **res)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
