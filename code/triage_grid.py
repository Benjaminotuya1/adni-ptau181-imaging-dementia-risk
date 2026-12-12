"""Cut-point grid for the staged policy, kappa, Greenwood intervals, NRI for PET-free vs full."""
import os, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.duration.hazard_regression import PHReg

# re-implement the few helpers needed to avoid re-running the bootstrap
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("OUT_DIR", os.path.join(HERE, "..", "results"))
os.makedirs(OUT, exist_ok=True)
H = 5.0
d = pd.read_csv(os.environ.get("COHORT", os.path.join(os.environ.get("WORK_DIR", os.path.join(HERE, "..")), "cohort.csv")))
T0 = ["age", "male", "edu", "mmse", "apo4"]
SETS = {
    "petfree": T0 + ["wmh_frac", "hippo_frac", "log_ptau181"],
    "full": T0 + ["log_ptau181", "centiloid", "wmh_frac", "hippo_frac"],
}
common = d.dropna(subset=SETS["full"] + ["t_event", "event"]).reset_index(drop=True)
T = common.t_event.values.astype(float); E = common.event.values.astype(int)


def cox(t, x, e):
    return PHReg(t, x, status=e, ties="efron").fit(disp=0)


def breslow(t, lp, e, s):
    H0 = 0.0
    for u in np.unique(t[(e == 1) & (t <= s)]):
        H0 += ((t == u) & (e == 1)).sum() / np.exp(lp[t >= u]).sum()
    return H0


def km_cens(t, e):
    order = np.argsort(t); t, e = t[order], e[order]
    G, prev = [], 1.0
    for s in np.unique(t):
        at = (t >= s).sum(); cens = ((t == s) & (e == 0)).sum()
        if at > 0: prev *= 1 - cens / at
        G.append(prev)
    return np.unique(t), np.array(G)


def g_at(u, G, s):
    i = np.searchsorted(u, s, side="right") - 1
    return G[i] if i >= 0 else 1.0


def weights5(t, e, s=H):
    u, G = km_cens(t, e); w = np.ones(len(t))
    for i in range(len(t)):
        if e[i] == 1 and t[i] <= s: w[i] = 1 / max(g_at(u, G, t[i] - 1e-9), 1e-6)
        elif t[i] > s: w[i] = 1 / max(g_at(u, G, s), 1e-6)
    return w


Xb = common[SETS["petfree"]].values.astype(float)
rb = cox(T, Xb, E); bb = np.asarray(rb.params, float); lpb = Xb @ bb
pb = 1 - np.exp(-breslow(T, lpb, E, H) * np.exp(lpb))
Xf = common[SETS["full"]].values.astype(float)
rf = cox(T, Xf, E); bf = np.asarray(rf.params, float); lpf = Xf @ bf
pf = 1 - np.exp(-breslow(T, lpf, E, H) * np.exp(lpf))

print("policy grid: lo/hi, referrals, 5y events outside the middle band, NB at 0.10/0.20/0.30")
ev = (E == 1) & (T <= H)
print(" lo    hi   ref%   events<lo  events>hi   NB0.10  NB0.20  NB0.30")
for lo in (0.02, 0.03, 0.05, 0.08):
    for hi in (0.30, 0.40, 0.50, 0.60, 1.01):
        band = (pb >= lo) & (pb <= hi)
        ref = band.mean()
        ev_lo = int((ev & (pb < lo)).sum())
        ev_hi = int((ev & (pb > hi)).sum())
        pst = np.where(band, pf, pb)
        nbs = []
        for pt in (0.10, 0.20, 0.30):
            w = weights5(T, E)
            tp = (pst >= pt) & (T <= H) & (E == 1)
            fp = (pst >= pt) & ((T > H) | (E == 0))
            nbs.append((w[tp].sum() / len(T)) - (w[fp].sum() / len(T)) * pt / (1 - pt))
        print("%.2f  %.2f  %5.1f%%   %3d        %3d      %+.3f  %+.3f  %+.3f"
              % (lo, hi, 100 * ref, ev_lo, ev_hi, nbs[0], nbs[1], nbs[2]))

# full-model NBs at the same thresholds for reference
w = weights5(T, E)
for pt in (0.10, 0.20, 0.30):
    tp = (pf >= pt) & (T <= H) & (E == 1); fp = (pf >= pt) & ((T > H) | (E == 0))
    print("full model NB at %.2f: %+.3f" % (pt, (w[tp].sum() / len(T)) - (w[fp].sum() / len(T)) * pt / (1 - pt)))

# NRI of full over petfree
def nri(t, e, pn, po, s=H):
    w = weights5(t, e, s); ev_ = (e == 1) & (t <= s); ne = t > s
    up = (pn > po).astype(float); dn = (pn < po).astype(float)
    a = (w[ev_] * up[ev_]).sum() / w[ev_].sum() - (w[ev_] * dn[ev_]).sum() / w[ev_].sum()
    b = (w[ne] * dn[ne]).sum() / w[ne].sum() - (w[ne] * up[ne]).sum() / w[ne].sum()
    return float(a + b)


print("NRI full over PET-free: %+.3f" % nri(T, E, pf, pb))

# Greenwood 5y KM risk per discordance cell
def km5(t, e):
    order = np.argsort(t); t, e = t[order], e[order]
    S, v = 1.0, 0.0
    for s0 in np.unique(t):
        if s0 > H: break
        at = (t >= s0).sum(); ev0 = ((t == s0) & (e == 1)).sum()
        if at > 0 and ev0 > 0:
            S *= 1 - ev0 / at
            v += ev0 / (at * (at - ev0)) if at > ev0 else 0
    se = S * np.sqrt(v)
    return 1 - S, (1 - S) - 1.96 * se, (1 - S) + 1.96 * se


pos_pl = common.log_ptau181 > np.log(20.0); pos_pet = common.centiloid >= 25
print("\ncell   n  ev  risk(95% CI)")
for a, b in [(False, False), (True, False), (False, True), (True, True)]:
    sel = (pos_pl == a) & (pos_pet == b)
    r, lo_, hi_ = km5(T[sel], E[sel])
    print("plasma%s/PET%s n=%3d ev=%2d %.3f (%.3f-%.3f)"
          % ("+" if a else "-", "+" if b else "-", int(sel.sum()), int(E[sel].sum()), r, lo_, hi_))

# kappa
tab = pd.crosstab(pos_pl, pos_pet).values
n = tab.sum(); po = np.trace(tab) / n
pe = (tab.sum(0) * tab.sum(1)).sum() / n**2
print("kappa %.3f, observed agreement %.3f" % ((po - pe) / (1 - pe), po))
