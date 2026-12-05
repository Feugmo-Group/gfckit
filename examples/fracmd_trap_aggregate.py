"""Aggregate the three-seed trap-model runs into the files read by fracmd_trap_figure.py and fracmd_drift_null.py.

    python fracmd_trap_aggregate.py DIR      # DIR holds trap_final_s{1,2,3}.npy and trap_null_s{1,2,3}.npy
Writes DIR/trap_agg.npy: {(comp, T, tag): dict(beta, diff, eb as (mean, sd over seeds), md, eamsd mean)}.
Tags: gauss_q (quenched Gaussian 0.6), gauss_a (annealed Gaussian 0.6),
null, expo_eq (exponential, equilibrium start where kT > E0, else fresh), gauss_fresh.
"""
import collections
import os
import sys

import numpy as np


def main(d):
    agg = collections.defaultdict(list)
    for s in (1, 2, 3):
        for r in np.load(os.path.join(d, f"trap_final_s{s}.npy"), allow_pickle=True):
            if r["dist"] == "expo":
                continue        # the exponential walk is taken from the null set (tag expo_eq, same start rule)
            tag = {"quenched_gauss": "gauss_q", "annealed_gauss": "gauss_a"}[f"{r['model']}_{r['dist']}"]
            agg[(r["comp"], float(r["T"]), tag)].append(r)
        for r in np.load(os.path.join(d, f"trap_null_s{s}.npy"), allow_pickle=True):
            agg[(r["comp"], float(r["T"]), r["tag"])].append(r)
    out = {}
    for k, rs in agg.items():
        e = {n: (float(np.mean([r[n] for r in rs])), float(np.std([r[n] for r in rs]))) for n in ("beta", "betat", "diff", "eb")}
        e["md"] = rs[0]["md"]
        e["eamsd"] = np.mean([r["eamsd"] for r in rs], axis=0)
        e["tau0"] = float(np.mean([r["tau0"] for r in rs]))
        e["n"] = len(rs)
        out[k] = e
    np.save(os.path.join(d, "trap_agg.npy"), out, allow_pickle=True)
    print(len(out), "entries from", sorted(set(k[2] for k in out)))


if __name__ == "__main__":
    main(sys.argv[1])
