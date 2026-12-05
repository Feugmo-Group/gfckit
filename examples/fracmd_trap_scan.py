"""Scan the width of the Gaussian trap distribution for the annealed and quenched walks, per composition.

The time scale tau0 is the only fitted quantity (it sets the 20 ns EAMSD). The cage plateau c is the MD EAMSD at
2 ps. The observables compared with the MD at 250 K are beta (last three decades), the TAMSD-EAMSD slope
difference, EB (20-2000 ps) and the P90/P10 ratio of the per-ion TAMSD at 200 ps. scale = 1 is the measured width.

    python fracmd_trap_scan.py OUT.npz
"""
import sys
from multiprocessing import Pool

import numpy as np

import fracmd_trap_models as m

# MD, 250 K, mean of the replicas: EAMSD at 2 ps (plateau c) and at 19.8 ns
MD = {"67": (0.359, 13.68), "70": (0.415, 20.17), "75": (0.433, 55.77)}
SCALES = (0.3, 0.45, 0.6, 0.75, 0.9, 1.0)


def job(a):
    model, kind, comp, scale = a
    c, e20 = MD[comp]
    r = m.run(model, kind, comp, 250.0, 1200, scale=scale, c=c, target=e20 - c)
    r["eamsd"] = r["eamsd"][::50]
    r["tamsd"] = r["tamsd"][::50]
    return r


if __name__ == "__main__":
    jobs = [(mod, "gauss", comp, sc) for comp in MD for mod in ("annealed", "quenched") for sc in SCALES]
    jobs += [(mod, "expo", comp, 1.0) for comp in MD for mod in ("annealed", "quenched")]
    with Pool(6) as p:
        res = p.map(job, jobs, chunksize=1)
    for r in res:
        m.show(r)
        print(f"        P10/P50/P90 of TAMSD(200 ps) = {np.round(r['m200_q'], 3)}", flush=True)
    np.save(sys.argv[1], np.array(res, dtype=object), allow_pickle=True)
