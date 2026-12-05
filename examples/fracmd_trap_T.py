"""Temperature dependence of the trap-model diagnostics against the MD.

For every composition and temperature the MD gives the cage plateau c (EAMSD at 2 ps) and the 20 ns EAMSD; the
only fitted quantity in a model is its time scale tau0, tuned to the 20 ns EAMSD. The depth distribution is fixed
by the 250 K landscape (Gaussian of the measured width times `scale`, or the exponential model with E0 from
the 80th-percentile tail, whose alpha = kT/E0 is then the model's prediction). Compared with the MD: beta (last
three decades), EAMSD and TAMSD slopes on 20-2000 ps, their difference, and EB.

    python fracmd_trap_T.py OUT.npy
"""
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np

import fracmd_trap_models as m
from fracmd_msd import load_tiers

HERE = os.path.dirname(os.path.abspath(__file__))
FR = os.path.join(HERE, "..", "data", "fracmd")
SCALE = float(os.environ.get("SCALE", "0.6"))   # Gaussian width as a fraction of the measured one
SEED = int(os.environ.get("SEED", "1"))
ELL = float(os.environ.get("ELL", "2.5"))      # hop length in A (the earlier run used 1.0)
TEMPS = {"67": (250, 275, 300, 350, 400, 500), "70": (250, 275, 300, 400, 500), "75": (250, 275, 300, 400, 500)}


def md_stats(comp, T):
    fs = sorted(glob.glob(os.path.join(FR, m.COMPS[comp], f"T{T}", "r*", "tamsd.npz")))
    z = [np.load(f) for f in fs]
    n = min(len(a["eamsd"]) for a in z)
    E = np.mean([a["eamsd"][:n] for a in z], axis=0)
    Tm = np.mean([a["tamsd"][:n] for a in z], axis=0)
    B = np.mean([a["eb"][:n] for a in z], axis=0)
    lag = np.arange(n) * m.DT
    s = (lag >= m.LAG_LO) & (lag <= m.LAG_HI) & (E > 0) & (Tm > 0)
    se = np.polyfit(np.log(lag[s]), np.log(E[s]), 1)[0]
    st = np.polyfit(np.log(lag[s]), np.log(Tm[s]), 1)[0]
    tl = np.logspace(np.log10(m.DT), np.log10(lag[-1]), 60)
    lt = np.log10(tl)
    ml = np.interp(tl, lag[1:], E[1:])
    sel = lt >= lt[-1] - 3.0
    beta = np.polyfit(lt[sel], np.log10(ml[sel]), 1)[0]
    bt = []
    for f in fs:
        t, mm = load_tiers(os.path.dirname(f))
        sel_t = np.log10(t) >= np.log10(t[-1]) - 3.0
        bt.append(np.polyfit(np.log10(t[sel_t]), np.log10(mm[sel_t]), 1)[0])
    return dict(c=float(E[1]), e20=float(E[-1]), beta=beta, betat=float(np.mean(bt)), slope_eamsd=se, slope_tamsd=st, diff=st - se,
                eb=float(np.nanmean(B[s])), nrep=len(fs))


def e0_tail(comp, q=0.8):
    d = np.load(os.path.join(FR, "landscape", m.COMPS[comp], "landscape.npz"))["depth_meV"]
    x = d[d >= np.quantile(d, q)]
    return float((x - np.quantile(d, q)).mean())


def job(a):
    comp, T, model, kind, scale = a
    md = md_stats(comp, T)
    r = m.run(model, kind, comp, float(T), 1200, scale=scale, c=md["c"], target=md["e20"] - md["c"],
              e0=e0_tail(comp), ell=ELL, seed=SEED)
    r["eamsd"] = r["eamsd"][::50]
    r["tamsd"] = r["tamsd"][::50]
    r["md"] = md
    return r


if __name__ == "__main__":
    jobs = []
    for comp, Ts in TEMPS.items():
        for T in Ts:
            jobs += [(comp, T, "annealed", "gauss", SCALE), (comp, T, "quenched", "gauss", SCALE),
                     (comp, T, "annealed", "expo", 1.0)]
    with Pool(8) as p:
        res = p.map(job, jobs, chunksize=1)
    np.save(sys.argv[1], np.array(res, dtype=object), allow_pickle=True)
    print("comp   T  model          | beta MD/mod | dslope MD/mod | EB MD/mod")
    for r in res:
        md = r["md"]
        tag = f"{r['model'][:4]} {r['dist']}{'' if r['dist']=='expo' else ' s=%.1f' % r['scale']}"
        print(f"x{r['comp']} {r['T']:4.0f} {tag:16s}| {md['beta']:.3f}/{r['beta']:.3f} | "
              f"{md['diff']:+.3f}/{r['diff']:+.3f} | {md['eb']:.2f}/{r['eb']:.2f}", flush=True)
