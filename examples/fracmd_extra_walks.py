"""Extra walk statistics (per-walker mobility and return probability).

For each composition at 250 K and each walk (quenched Gaussian, annealed Gaussian, no disorder) with the settings of Fig. 7
(width 0.6 of the measured one, hop 2.5 A, time scale tuned to the 20 ns EAMSD, equilibrium start), stores the per-walker
TAMSD at 200 ps and the return probability R(tau) = P(walker on the same lattice site after a lag tau), origin-averaged.

    python fracmd_extra_walks.py OUT.npy [seeds, default 1,2,3]
"""
import sys
from multiprocessing import Pool

import numpy as np

import fracmd_trap_models as m
from fracmd_trap_T import md_stats

LAGS_PS = (2.0, 20.0, 200.0, 2000.0, 10000.0)
WALKS = (("quenched", 0.6), ("annealed", 0.6), ("annealed", 0.0))     # model, width scale (0 = no disorder)


def returns(X, ell):
    n = np.rint(X / np.float32(ell)).astype(np.int16)                  # lattice sites, (frames, walkers, 3)
    out = []
    for lag in LAGS_PS:
        k = int(round(lag / m.DT))
        o = np.arange(0, len(n) - k, max(1, (len(n) - k) // 200))
        out.append(np.mean(np.all(n[o + k] == n[o], axis=2)))
    return np.array(out)


def job(a):
    comp, model, sc, seed = a
    md = md_stats(comp, 250)
    r = m.run(model, "gauss", comp, 250.0, 1200, scale=sc, c=md["c"], target=md["e20"] - md["c"], ell=2.5, seed=seed,
              keep_X=True)
    out = dict(comp=comp, model=model, scale=sc, seed=seed, m200=r["m200"], ret=returns(r["X"], 2.5), p90p10=r["mobility_p90_p10"])
    print(comp, model, sc, seed, f"P90/P10 {out['p90p10']:.1f}", np.round(out["ret"], 4), flush=True)
    return out


if __name__ == "__main__":
    seeds = [int(s) for s in (sys.argv[2] if len(sys.argv) > 2 else "1,2,3").split(",")]
    jobs = [(c, mod, sc, s) for c in ("67", "70", "75") for mod, sc in WALKS for s in seeds]
    with Pool(8) as p:
        res = p.map(job, jobs, chunksize=1)
    np.save(sys.argv[1], np.array(res, dtype=object), allow_pickle=True)
    print("saved", sys.argv[1])
