"""Three pre-specified secondary analyses on the complete-case sample:

1. PET-free prognosis: clinical + MRI + plasma p-tau181 versus the full model.
2. Two-stage contingent triage simulation (blood first, PET only for the borderline band).
3. Discordance audit: plasma-positive / PET-negative versus the reverse.
"""
import os, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.duration.hazard_regression import PHReg

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("OUT_DIR", os.path.join(HERE, "..", "results"))
os.makedirs(OUT, exist_ok=True)
H = 5.0
d = pd.read_csv(os.environ.get("COHORT", os.path.join(os.environ.get("WORK_DIR", os.path.join(HERE, "..")), "cohort.csv")))
T0 = ["age", "male", "edu", "mmse", "apo4"]
SETS = {
    "clinical":      T0,
    "mri":           T0 + ["wmh_frac", "hippo_frac"],
    "pet":           T0 + ["centiloid"],
    "blood":         T0 + ["log_ptau181"],
    "petfree":       T0 + ["wmh_frac", "hippo_frac", "log_ptau181"],
    "full":          T0 + ["log_ptau181", "centiloid", "wmh_frac", "hippo_frac"],
}
common = d.dropna(subset=SETS["full"] + ["t_event", "event"]).reset_index(drop=True)
T = common.t_event.values.astype(float)
E = common.event.values.astype(int)
print("n =", len(common), "events =", int(E.sum()))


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
        if at > 0:
            prev *= 1 - cens / at
        G.append(prev)
    return np.unique(t), np.array(G)


def g_at(u, G, s):
    i = np.searchsorted(u, s, side="right") - 1
    return G[i] if i >= 0 else 1.0


def weights5(t, e, s=H):
    u, G = km_cens(t, e)
    w = np.ones(len(t))
    for i in range(len(t)):
        if e[i] == 1 and t[i] <= s: w[i] = 1 / max(g_at(u, G, t[i] - 1e-9), 1e-6)
        elif t[i] > s: w[i] = 1 / max(g_at(u, G, s), 1e-6)
    return w


def cindex(t, e, lp):
    num = den = 0.0
    for i in np.where(e == 1)[0]:
        later = t > t[i]
        if later.sum() == 0: continue
        num += ((lp[later] < lp[i]).sum() + 0.5 * (lp[later] == lp[i]).sum())
        den += later.sum()
    return num / den if den else np.nan


def auc5(t, e, p, s=H):
    w = weights5(t, e, s)
    case = (e == 1) & (t <= s); ctrl = t > s
    if case.sum() < 5 or ctrl.sum() < 5: return np.nan
    return float(((p[case][:, None] > p[ctrl][None, :]).astype(float)
                  + 0.5 * (p[case][:, None] == p[ctrl][None, :])).dot(w[ctrl]).dot(w[case])
                 / (w[case].sum() * w[ctrl].sum()))


def slope(t, e, p, s=H):
    w = weights5(t, e, s)
    y = ((e == 1) & (t <= s)).astype(float)
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1 - 1e-6))
    r = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial(), freq_weights=w).fit()
    return float(r.params[1])


def obs5(t, e, s=H):
    order = np.argsort(t); t, e = t[order], e[order]
    S = 1.0
    for s0 in np.unique(t):
        if s0 > s: break
        at = (t >= s0).sum(); ev = ((t == s0) & (e == 1)).sum()
        if at > 0: S *= 1 - ev / at
    return 1 - S


def nri(t, e, pn, po, s=H):
    w = weights5(t, e, s)
    ev = (e == 1) & (t <= s); ne = t > s
    up = (pn > po).astype(float); dn = (pn < po).astype(float)
    a = (w[ev] * up[ev]).sum() / w[ev].sum() - (w[ev] * dn[ev]).sum() / w[ev].sum()
    b = (w[ne] * dn[ne]).sum() / w[ne].sum() - (w[ne] * up[ne]).sum() / w[ne].sum()
    return float(a + b)


def nb(t, e, p, pt, s=H):
    w = weights5(t, e, s)
    tp = (p >= pt) & (t <= s) & (e == 1)
    fp = (p >= pt) & ((t > s) | (e == 0))
    return float((w[tp].sum() / len(p)) - (w[fp].sum() / len(p)) * pt / (1 - pt))


def fit_pred(xs, data=None):
    data = common if data is None else data
    X = data[xs].values.astype(float)
    r = cox(data.t_event.values.astype(float), X, data.event.values.astype(int))
    b = np.asarray(r.params, float)
    lp = X @ b
    p = 1 - np.exp(-breslow(data.t_event.values.astype(float), lp, data.event.values.astype(int), H) * np.exp(lp))
    return b, lp, p


res = {}
for k, xs in SETS.items():
    b, lp, p = fit_pred(xs)
    res[k] = dict(n=len(common), events=int(E.sum()), c=cindex(T, E, lp), auc=auc5(T, E, p),
                  oe=float(p.mean() / obs5(T, E)), slope=slope(T, E, p), mean_p=float(p.mean()))
    print("%-9s C %.4f  AUC %.4f  O:E %.2f  slope %.2f  mean p %.3f"
          % (k, res[k]["c"], res[k]["auc"], res[k]["oe"], res[k]["slope"], res[k]["mean_p"]))

# paired bootstrap for the contrasts that matter
rng = np.random.default_rng(20261212)
B = 200
BOOT_MODELS = ["petfree", "full", "mri", "blood"]
pairs = [("petfree", "full"), ("mri", "full"), ("blood", "full"), ("mri", "petfree")]
boot = {p: [] for p in pairs}
lps = {}
for k in SETS:
    lps[k] = fit_pred(SETS[k])[1]
acs = {k: cindex(T, E, lps[k]) for k in SETS}
aucs = {k: auc5(T, E, fit_pred(SETS[k])[2]) for k in SETS}
print("apparent dC petfree-full %.3f | mri-full %.3f | blood-full %.3f | mri-petfree %.3f"
      % (acs["petfree"] - acs["full"], acs["mri"] - acs["full"], acs["blood"] - acs["full"],
         acs["mri"] - acs["petfree"]))
for b_ in range(B):
    idx = rng.integers(0, len(common), len(common))
    Tb, Eb = T[idx], E[idx]
    cvals = {}
    for k in BOOT_MODELS:
        xs = SETS[k]
        bs = common.iloc[idx]
        try:
            Xb = bs[xs].values.astype(float)
            rb = cox(bs.t_event.values.astype(float), Xb, bs.event.values.astype(int))
            lp_b = Xb @ np.asarray(rb.params, float)
            cvals[k] = cindex(bs.t_event.values.astype(float), bs.event.values.astype(int), lp_b)
            # evaluate the bootstrap-fitted model on the bootstrap sample for paired dC
        except Exception:
            cvals = None
            break
    if cvals is None:
        continue
    for (a, c) in pairs:
        boot[(a, c)].append(cvals[a] - cvals[c])

for (a, c), v in boot.items():
    v = np.array(v)
    print("bootstrap dC %-9s - %-9s: mean %+.3f  95%% CI %+.3f to %+.3f"
          % (a, c, v.mean(), np.percentile(v, 2.5), np.percentile(v, 97.5)))

# ---------------------------------------------------------------- staged triage
p_blood = fit_pred(SETS["petfree"])[2]
p_full = fit_pred(SETS["full"])[2]
lo, hi = 0.05, 0.40
band = (p_blood >= lo) & (p_blood <= hi)
n_ref = int(band.sum())
print("\nstaged triage: referred to PET %d / %d (%.1f%%), spared %.1f%%"
      % (n_ref, len(common), 100 * n_ref / len(common), 100 * (1 - n_ref / len(common))))
# events by band
evband = ((E == 1) & (T <= H))
print("5-year events in low band %d / %d, middle %d / %d, high %d / %d"
      % (int((evband & (p_blood < lo)).sum()), int((p_blood < lo).sum()),
         int((evband & band).sum()), int(band.sum()),
         int((evband & (p_blood > hi)).sum()), int((p_blood > hi).sum())))
print("low-band 5y KM risk %.3f, high-band %.3f"
      % (obs5(T[p_blood < lo], E[p_blood < lo]), obs5(T[p_blood > hi], E[p_blood > hi])))

# staged risk: middle band gets full-model risk, others keep blood risk
p_stage = np.where(band, p_full, p_blood)
ths = [0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40]
print("\nthreshold  NB staged  NB full  NB blood  NB all")
for pt in ths:
    print("%.2f       %+.3f     %+.3f   %+.3f   %+.3f"
          % (pt, nb(T, E, p_stage, pt), nb(T, E, p_full, pt), nb(T, E, p_blood, pt), nb(T, E, p_full * 0 + 1, pt)))

# ---------------------------------------------------------------- discordance
pos_pl = common.log_ptau181 > np.log(20.0)
pos_pet = common.centiloid >= 25
print("\ndiscordance (plasma >20 pg/mL, Centiloid >=25):")
for a, b in [(False, False), (True, False), (False, True), (True, True)]:
    sel = (pos_pl == a) & (pos_pet == b)
    tt, ee = T[sel], E[sel]
    print("plasma %s / PET %s : n=%3d events=%2d 5y KM risk %.3f hippo mean %.2f centiloid mean %.1f ptau mean %.1f"
          % ("+" if a else "-", "+" if b else "-", int(sel.sum()), int(ee.sum()),
             obs5(tt, ee), common.hippo_frac[sel].mean(), common.centiloid[sel].mean(),
             common.ptau181[sel].mean()))
print("agreement: %.1f%% (kappa not computed)"
      % (100 * ((pos_pl == pos_pet).sum() / len(common))))

json.dump({"models": res,
           "bootstrap_dC": {f"{a}-{c}": [float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                            for (a, c), v in boot.items()},
           "triage": {"referred": n_ref, "n": len(common), "lo": lo, "hi": hi}},
          open(os.path.join(OUT, "triage.json"), "w"), indent=2)
print("\nwritten triage.json")
