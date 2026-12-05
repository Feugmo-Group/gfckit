"""Trap models built from the measured site-energy distribution.

This script tests whether a walk whose trap depths follow the distribution measured in the glass (close to
Gaussian, not exponential) can reproduce the anomalous transport, and whether it shows the TAMSD/EAMSD gap
that a divergent-mean CTRW would. Two non-interacting walks on a cubic lattice (hop length 1):

  annealed   a fresh depth E is drawn at every hop (the CTRW; waiting times are independent)
  quenched   depths are drawn once per site and kept (a single realisation of the disorder, so the walker
             revisits the same traps; this is the master equation with quenched disorder)

Waiting time at a site of depth E is exponential with mean tau0 * exp(E / kT). The depth distribution is
(gauss) a Gaussian with the measured width, (emp) the measured site energies resampled, (depth) the
below-median depths, or (expo) an exponential of width E0 (control: the exponential model, alpha = kT/E0).
tau0 is fixed so that the MEAN waiting time equals the measured one (finite for every non-exponential
distribution), so there is no free parameter. Walkers start in equilibrium (annealed: size-biased first
depth; quenched: site probability proportional to its mean waiting time), as the MD ions do. The output is
analysed exactly as the MD runs: EAMSD and TAMSD on a 2 ps grid to 20 ns, slopes on 20-2000 ps, EB,
beta over the last three decades.

    python fracmd_trap_models.py MODEL DIST COMP [T=250] [NWALK=2000] [TAU_MEAN_PS=176.7] [SEED=1]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fracmd_tamsd import tamsd_fft  # noqa: E402

KB = 0.08617333            # meV / K
DT = 2.0                   # ps, frame spacing of traj_long
NF = 10001
TEND = (NF - 1) * DT       # 20 ns
LAG_LO, LAG_HI = 20.0, 2000.0
DATA = os.path.join(HERE, "..", "data", "fracmd", "landscape")
COMPS = {"67": "67Li2S-33P2S5", "70": "70Li2S-30P2S5", "75": "75Li2S-25P2S5"}


class Dist:
    """Trap depths E (meV, larger = deeper) with a sampler and the size-biased sampler."""

    def __init__(self, kind, comp, kT, rng, e0=None, scale=1.0):
        self.kind, self.kT, self.rng = kind, kT, rng
        d = np.load(os.path.join(DATA, COMPS[comp], "landscape.npz"))
        se = d["site_energies_meV"]
        if kind == "gauss":
            self.mu, self.sig = 0.0, se.std() * scale
            self.pool = None
        elif kind == "emp":
            self.pool = np.median(se) - se
            self.pool = self.pool.mean() + scale * (self.pool - self.pool.mean())
        elif kind == "depth":
            self.pool = d["depth_meV"]
        elif kind == "expo":
            self.pool = None
            self.e0 = e0
        else:
            raise ValueError(kind)
        if self.pool is not None:
            w = np.exp((self.pool - self.pool.max()) / kT)
            self.w = w / w.sum()

    def sample(self, shape):
        if self.kind == "gauss":
            return self.rng.normal(self.mu, self.sig, shape)
        if self.kind == "expo":
            return self.rng.exponential(self.e0, shape)
        return self.rng.choice(self.pool, size=shape)

    def sample_biased(self, n):
        """Depth of the site an equilibrium walker sits on (probability proportional to tau(E) p(E))."""
        if self.kind == "gauss":
            return self.rng.normal(self.mu + self.sig ** 2 / self.kT, self.sig, n)
        if self.kind == "expo":
            if self.kT <= self.e0:
                return np.full(n, np.nan)   # mean diverges for alpha <= 1: no equilibrium start exists
            return self.rng.exponential(1.0 / (1.0 / self.e0 - 1.0 / self.kT), n)
        return self.rng.choice(self.pool, size=n, p=self.w)

    def mean_boltzmann(self):
        """<exp(E/kT)>, the factor linking the median-free tau0 to the mean waiting time."""
        if self.kind == "gauss":
            return np.exp(0.5 * (self.sig / self.kT) ** 2)
        if self.kind == "expo":
            return np.nan
        return np.mean(np.exp(self.pool / self.kT))


def hops_to_grid(tcum, pos, grid):
    """Position at each grid time: the position after the hops finished by then."""
    idx = np.searchsorted(tcum, grid, side="right")
    out = np.zeros((len(grid), 3), np.float32)
    ok = idx > 0
    out[ok] = pos[idx[ok] - 1]
    return out


def annealed(dist, tau0, nw, rng, start="eq"):
    K = 4000
    while True:
        E = dist.sample((nw, K))
        wait = tau0 * np.exp(E / dist.kT) * rng.exponential(size=(nw, K))
        if start == "eq":
            Eb = dist.sample_biased(nw)
            if not np.isnan(Eb).any():
                wait[:, 0] = tau0 * np.exp(Eb / dist.kT) * rng.exponential(size=nw)
        tcum = np.cumsum(wait, axis=1)
        if tcum[:, -1].min() > TEND:
            break
        K *= 2
    ax = rng.integers(0, 3, (nw, K))
    sg = rng.choice([-1, 1], (nw, K))
    step = np.zeros((nw, K, 3), np.int32)
    np.put_along_axis(step, ax[..., None], sg[..., None], axis=2)
    pos = np.cumsum(step, axis=1)
    grid = np.arange(NF) * DT
    X = np.empty((NF, nw, 3), np.float32)
    for w in range(nw):
        X[:, w, :] = hops_to_grid(tcum[w], pos[w], grid)
    return X, wait


def quenched(dist, tau0, nw, rng, L=48, start="eq"):
    nsite = L ** 3
    E = dist.sample(nsite) if dist.kind != "expo" else dist.sample(nsite)
    tau = tau0 * np.exp(E / dist.kT)
    if dist.kind == "expo" or start == "fresh":
        site = rng.integers(0, nsite, nw)
    else:
        p = tau / tau.sum()
        site = rng.choice(nsite, size=nw, p=p)
    ijk = np.stack(np.unravel_index(site, (L, L, L)), axis=1).astype(np.int64)
    disp = np.zeros((nw, 3), np.int32)
    t = np.zeros(nw)
    T_list, P_list, W_list = [], [], []
    alive = np.ones(nw, bool)
    while alive.any():
        sid = np.ravel_multi_index((ijk[:, 0] % L, ijk[:, 1] % L, ijk[:, 2] % L), (L, L, L))
        w = tau[sid] * rng.exponential(size=nw)
        t = t + w
        ax = rng.integers(0, 3, nw)
        sg = rng.choice([-1, 1], nw)
        ijk[np.arange(nw), ax] += sg
        disp[np.arange(nw), ax] += sg
        T_list.append(t.copy())
        P_list.append(disp.copy())
        W_list.append(w)
        alive = t < TEND
        if len(T_list) > 400000:
            break
    Tm, Pm = np.array(T_list).T, np.array(P_list).transpose(1, 0, 2)
    grid = np.arange(NF) * DT
    X = np.empty((NF, nw, 3), np.float32)
    for w in range(nw):
        X[:, w, :] = hops_to_grid(Tm[w], Pm[w], grid)
    return X, np.array(W_list).T


def analyse(X, wait, c=0.0):
    nf, na, _ = X.shape
    d = X - X[0]
    eamsd = np.square(d).sum(axis=2).mean(axis=1)
    tam = np.empty((na, nf))
    for a in range(na):
        tam[a] = tamsd_fft(X[:, a, :].astype(np.float64))
    tam[:, 1:] += c
    eamsd = eamsd.copy()
    eamsd[1:] += c
    tamsd = tam.mean(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        eb = tam.var(axis=0) / np.square(tam.mean(axis=0))
    lag = np.arange(nf) * DT
    sel = (lag >= LAG_LO) & (lag <= LAG_HI) & (eamsd > 0) & (tamsd > 0)
    se = np.polyfit(np.log(lag[sel]), np.log(eamsd[sel]), 1)[0]
    st = np.polyfit(np.log(lag[sel]), np.log(tamsd[sel]), 1)[0]
    # beta over the last three decades, fitted on log-spaced samples (as the MSD tiers are)
    tl = np.logspace(np.log10(DT), np.log10(TEND), 60)
    ml = np.interp(tl, lag[1:], eamsd[1:])
    lt = np.log10(tl)
    s = lt >= lt[-1] - 3.0
    beta = np.polyfit(lt[s], np.log10(ml[s]), 1)[0]
    # beta with the MSD-tier estimator: the MSD tiers (0.1 ps spacing from 10 ps to 1 ns, 10 ps spacing from 1 to
    # 20 ns), log-log fit over the last three decades, uniform in t within each tier
    t_tier = np.concatenate([np.arange(10.0, 1000.0 + 1e-9, 0.1), np.arange(1010.0, TEND + 1e-9, 10.0)])
    m_tier = np.interp(t_tier, lag, eamsd)
    sel_t = t_tier >= TEND / 1000.0
    betat = np.polyfit(np.log10(t_tier[sel_t]), np.log10(m_tier[sel_t]), 1)[0]
    # per-walker mobility spread (displacement over the full window), P90/P10
    m200 = tam[:, int(200.0 / DT)]               # per-walker TAMSD at 200 ps, as in per_atom_mobility.npz
    q = np.percentile(m200, [10, 50, 90])
    mob = q[2] / q[0]
    # waiting-time diagnostics on the hop waits, first and second half of the walkers' list
    wt = wait[wait > 0].ravel() if wait.ndim == 2 else wait
    half = len(wt) // 2
    tmin = np.percentile(wt, 90)
    x = wt[wt >= tmin]
    hill = len(x) / np.sum(np.log(x / tmin))
    return dict(m200=m200, m200_q=q, beta=beta, betat=betat, slope_eamsd=se, slope_tamsd=st, diff=st - se, eb=float(np.nanmean(eb[sel])),
                mobility_p90_p10=mob, wait_mean_h1=wt[:half].mean(), wait_mean_h2=wt[half:].mean(), hill=hill,
                eamsd=eamsd, tamsd=tamsd)


def run(model, kind, comp, T=250.0, nw=2000, seed=1, e0=31.0, scale=1.0, c=0.0, target=None, tau0=None, ell=2.5, keep_X=False, start="eq"):
    """One model. If target (A^2) is given, tau0 is tuned so that the jump part of the EAMSD at 20 ns equals it
    (the only fitted quantity: the time scale); otherwise tau0 is taken as given or from 1 ps."""
    kT = KB * T

    def once(t0, n, sd):
        rng = np.random.default_rng(sd)
        dist = Dist(kind, comp, kT, rng, e0=e0, scale=scale)
        X, wait = (annealed if model == "annealed" else quenched)(dist, t0, n, rng, start=start)
        return X * np.float32(ell), wait

    t0 = tau0 or 100.0
    if target is not None:
        lt = np.log(t0)
        pts = []
        for it in range(8):
            X, _ = once(np.exp(lt), 400, seed + 100 + it)
            m = float(np.square(X[-1] - X[0]).sum(axis=1).mean())
            pts.append((lt, np.log(max(m, 1e-9))))
            err = np.log(max(m, 1e-9)) - np.log(target)
            if abs(err) < 0.05:
                break
            lt += err                       # MSD is close to proportional to 1/tau0 in the Fickian limit
        t0 = float(np.exp(lt))
    X, wait = once(t0, nw, seed)
    res = analyse(X, wait, c)
    if keep_X:
        res["X"] = X
    res.update(model=model, dist=kind, comp=comp, T=T, tau0=t0, scale=scale, ell=ell, start=start,
               jump20ns=float(np.square(X[-1] - X[0]).sum(axis=1).mean()))
    return res


def show(r):
    print(f"{r['model']:8s} {r['dist']:5s} x={r['comp']} T={r['T']:.0f} s={r['scale']:.2f} tau0={r['tau0']:.3g} ps  MSD20ns={r['jump20ns']:.1f} beta={r['beta']:.3f}  "
          f"slope EAMSD {r['slope_eamsd']:.3f} TAMSD {r['slope_tamsd']:.3f} diff {r['diff']:+.3f}  EB {r['eb']:.2f}  "
          f"P90/P10 {r['mobility_p90_p10']:.1f}  <wait> h1/h2 {r['wait_mean_h1']:.1f}/{r['wait_mean_h2']:.1f}  Hill {r['hill']:.2f}",
          flush=True)


if __name__ == "__main__":
    a = sys.argv
    r = run(a[1], a[2], a[3], T=float(a[4]) if len(a) > 4 else 250.0, nw=int(a[5]) if len(a) > 5 else 2000,
            scale=float(a[6]) if len(a) > 6 else 1.0, c=0.36, target=13.3)
    show(r)
