"""Width of the Gaussian trap distribution that reproduces EB, per hop length (companion to fracmd_trap_T.py).

    ELL=2.5 python fracmd_trap_width.py OUT.npy
"""
import os
import sys
from multiprocessing import Pool

import numpy as np

import fracmd_trap_models as m
from fracmd_trap_T import md_stats

ELL = float(os.environ.get("ELL", "2.5"))
SCALES = (0.3, 0.4, 0.5, 0.6, 0.7)


def job(a):
    comp, T, model, sc = a
    md = md_stats(comp, T)
    r = m.run(model, "gauss", comp, float(T), 1500, scale=sc, c=md["c"], target=md["e20"] - md["c"], ell=ELL)
    r["md"] = md
    r["eamsd"] = r["eamsd"][::50]
    r["tamsd"] = r["tamsd"][::50]
    return r


if __name__ == "__main__":
    jobs = [(c, T, mod, sc) for c in ("67", "70", "75") for T in (250, 300) for mod in ("annealed", "quenched")
            for sc in SCALES]
    with Pool(10) as p:
        res = p.map(job, jobs, chunksize=1)
    np.save(sys.argv[1], np.array(res, dtype=object), allow_pickle=True)
    for r in res:
        md = r["md"]
        print(f"x{r['comp']} {r['T']:.0f} {r['model'][:4]} s={r['scale']:.1f} | beta {md['beta']:.3f}/{r['beta']:.3f} | "
              f"dslope {md['diff']:+.3f}/{r['diff']:+.3f} | EB {md['eb']:.2f}/{r['eb']:.2f} | "
              f"P90/P10 {r['mobility_p90_p10']:.1f}", flush=True)
