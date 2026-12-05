"""Controls for the trap-model comparison (controls): a walk with no disorder, an equilibrium start for the
exponential walk where one exists (kT > E0, finite mean), and a fresh (non-equilibrium) start for the Gaussian walk.

Same time-scale fit, plateau and hop length as fracmd_trap_T.py.   SEED=1 ELL=2.5 python fracmd_trap_null.py OUT.npy
"""
import os
import sys
from multiprocessing import Pool

import numpy as np

import fracmd_trap_models as m
from fracmd_trap_T import TEMPS, e0_tail, md_stats

ELL = float(os.environ.get("ELL", "2.5"))
SEED = int(os.environ.get("SEED", "1"))


def job(a):
    comp, T, tag, model, kind, scale, start = a
    md = md_stats(comp, T)
    r = m.run(model, kind, comp, float(T), 1200, scale=scale, c=md["c"], target=md["e20"] - md["c"],
              e0=e0_tail(comp), ell=ELL, seed=SEED, start=start)
    r["eamsd"] = r["eamsd"][::50]
    r["tamsd"] = r["tamsd"][::50]
    r["md"] = md
    r["tag"] = tag
    return r


if __name__ == "__main__":
    jobs = []
    for comp, Ts in TEMPS.items():
        for T in Ts:
            jobs += [(comp, T, "null", "annealed", "gauss", 0.0, "eq"),
                     (comp, T, "expo_eq", "annealed", "expo", 1.0, "eq"),
                     (comp, T, "gauss_fresh", "annealed", "gauss", 0.6, "fresh")]
    with Pool(10) as p:
        res = p.map(job, jobs, chunksize=1)
    np.save(sys.argv[1], np.array(res, dtype=object), allow_pickle=True)
    for r in res:
        md = r["md"]
        print(f"x{r['comp']} {r['T']:4.0f} {r['tag']:12s}| beta {md['beta']:.3f}/{r['beta']:.3f} | dslope "
              f"{md['diff']:+.3f}/{r['diff']:+.3f} | EB {md['eb']:.2f}/{r['eb']:.2f}", flush=True)
