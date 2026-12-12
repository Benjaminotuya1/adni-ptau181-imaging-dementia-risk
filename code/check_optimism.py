"""Harrell optimism correction for the four-model head-to-head comparison.

Each bootstrap resample refits the model and evaluates it twice: on the resample
(apparent) and on the original sample (test). Mean difference = optimism,
subtracted from the apparent performance to give an optimism-corrected estimate.
"""
import os, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.duration.hazard_regression import PHReg

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("RESULTS_DIR", os.path.join(HERE, "..", "results"))
H = 5.0
ROOT = os.environ.get("WORK_DIR", os.path.join(HERE, ".."))
d = pd.read_csv(os.path.join(OUT, "cohort.csv")) if os.path.exists(os.path.join(OUT, "cohort.csv")) else pd.read_csv(os.path.join(ROOT, "cohort.csv"))

XS = {
    "base": ["age", "male", "edu", "mmse", "apo4"],
    "plasma": ["age", "male", "edu", "mmse", "apo4", "log_ptau181"],
    "imaging": ["age", "male", "edu", "mmse", "apo4", "centiloid", "wmh_frac", "hippo_frac"],
    "combined": ["age", "male", "edu", "mmse", "apo4", "log_ptau181", "centiloid", "wmh_frac", "hippo_frac"],
}
common = d.dropna(subset=XS["combined"] + ["t_event", "event"]).reset_index(drop=True)
T = common.t_event.values.astype(float)
E = common.event.values.astype(int)


def km_cens(t, e):
    order = np.argsort(t); t, e = t[order], e[order]
    uniq = np.unique(t); G, prev = [], 1.0
    for s in uniq:
        at = (t >= s).sum()
        cens = ((t == s) & (e == 0)).sum()
        if at > 0:
            prev *= 1 - cens / at
        G.append(prev)
    return uniq, np.array(G)


def weights5(t, e, s=H):
    uniq, G = km_cens(t, e)
    w = np.ones(len(t))
    for i in range(len(t)):
        if e[i] == 1 and t[i] <= s:
            idx = np.searchsorted(uniq, t[i] - 1e-9, side="right") - 1
            w[i] = 1.0 / max(G[idx] if idx >= 0 else 1.0, 1e-6)
        elif t[i] > s:
            idx = np.searchsorted(uniq, s, side="right") - 1
            w[i] = 1.0 / max(G[idx] if idx >= 0 else 1.0, 1e-6)
    return w


def cindex(t, e, lp):
    num = den = 0.0
    for i in np.where(e == 1)[0]:
        later = t > t[i]
        if later.sum() == 0:
            continue
        num += ((lp[later] < lp[i]).sum() + 0.5 * (lp[later] == lp[i]).sum())
        den += later.sum()
    return num / den if den else np.nan


def auc5(t, e, p, s=H):
    w = weights5(t, e, s)
    case = (e == 1) & (t <= s)
    ctrl = t > s
    if case.sum() < 5 or ctrl.sum() < 5:
        return np.nan
    pc, pk = np.asarray(p)[case], np.asarray(p)[ctrl]
    wc, wk = w[case], w[ctrl]
    num = den = 0.0
    for a, wa in zip(pc, wc):
        cmp_ = (a > pk).astype(float) + 0.5 * (a == pk)
        num += wa * (cmp_ * wk).sum(); den += wa * wk.sum()
    return num / den


def calib_slope(t, e, p, s=H):
    w = weights5(t, e, s)
    y = ((e == 1) & (t <= s)).astype(float)
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1 - 1e-6))
    try:
        r = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial(), freq_weights=w).fit()
        return float(r.params[1])
    except Exception:
        return np.nan


def surv5(t, lp, e, lpnew):
    H0 = 0.0
    for u in np.unique(t[(e == 1) & (t <= H)]):
        at = t >= u
        dd = ((t == u) & (e == 1)).sum()
        H0 += dd / np.exp(lp[at]).sum()
    return np.exp(-H0 * np.exp(np.asarray(lpnew, float)))


def fit(xs, data):
    X = data[xs].values.astype(float)
    r = PHReg(data.t_event.values.astype(float), X,
              status=data.event.values.astype(int), ties="efron").fit(disp=0)
    return np.asarray(r.params, float)


rng = np.random.default_rng(20261212)
B = 300
out = {}
for name, xs in XS.items():
    X0 = common[xs].values.astype(float)
    beta0 = fit(xs, common)
    lp0 = X0 @ beta0
    p0 = 1 - surv5(T, lp0, E, lp0)
    app_c, app_auc, app_slope = cindex(T, E, lp0), auc5(T, E, p0), calib_slope(T, E, p0)
    rows = []
    for b in range(B):
        idx = rng.integers(0, len(common), len(common))
        bs = common.iloc[idx].reset_index(drop=True)
        try:
            bb = fit(xs, bs)
        except Exception:
            continue
        tb, eb = bs.t_event.values.astype(float), bs.event.values.astype(int)
        lpb = bs[xs].values.astype(float) @ bb
        pb = 1 - surv5(tb, lpb, eb, lpb)
        lp_o = X0 @ bb
        p_o = 1 - surv5(T, lp0, E, lp_o)
        rows.append([cindex(tb, eb, lpb) - cindex(T, E, lp_o),
                     auc5(tb, eb, pb) - auc5(T, E, p_o)])
    o = np.array(rows, float)
    o = o[~np.isnan(o).any(axis=1)]
    out[name] = dict(n=int(len(common)), events=int(E.sum()), reps=int(len(o)),
                     apparent_c=float(app_c), apparent_auc=float(app_auc), apparent_slope=float(app_slope),
                     mean_optimism_c=float(o[:, 0].mean()), sd_optimism_c=float(o[:, 0].std()),
                     mean_optimism_auc=float(o[:, 1].mean()),
                     corrected_c=float(app_c - o[:, 0].mean()),
                     corrected_auc=float(app_auc - o[:, 1].mean()))
    print("%-9s C %.3f -> %.3f | AUC %.3f -> %.3f | optimism C %.3f (SD %.3f) AUC %.3f"
          % (name, app_c, out[name]["corrected_c"], app_auc, out[name]["corrected_auc"],
             out[name]["mean_optimism_c"], out[name]["sd_optimism_c"], out[name]["mean_optimism_auc"]))

json.dump(out, open(os.path.join(OUT, "optimism.json"), "w"), indent=2)
print("reps used:", {k: v["reps"] for k, v in out.items()})
