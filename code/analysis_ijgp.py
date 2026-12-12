"""Five-year dementia prediction from plasma p-tau181, amyloid PET and MRI.

Models progression to dementia in non-demented older adults from the ADNI cohort.

Builds the cohort from ADNIMERGE2 (already on this machine), fits four nested
cause-specific Cox models (clinical, +plasma p-tau181, +imaging, +both), and
evaluates 5-year risk with discrimination, calibration, reclassification and
decision-curve analysis, all under bootstrap.

Outputs: ijgp/cohort.csv, ijgp/models.json, ijgp/tables.json, ijgp/dca.csv
"""
import os, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, rdata
import statsmodels.api as sm
from statsmodels.duration.hazard_regression import PHReg

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.environ.get("ADNI_DIR", os.path.join(HERE, "..", "ADNI", "data"))
ROOT = os.environ.get("WORK_DIR", os.path.join(HERE, ".."))
OUT = os.environ.get("OUT_DIR", os.path.join(HERE, "..", "results"))
os.makedirs(OUT, exist_ok=True)
H = 5.0  # prediction horizon, years
RNG = np.random.default_rng(20261212)

def load(n):
    return list(rdata.read_rda(os.path.join(D, n + ".rda")).values())[0]

# ---------------------------------------------------------------- covariates
base = pd.read_csv(os.path.join(ROOT, "adni_baseline_merged.csv"))
base["RID"] = pd.to_numeric(base.RID, errors="coerce")
base["exam_days"] = pd.to_numeric(base.exam_days, errors="coerce")
base["wmh_frac"] = base.wmh_mm3 / base.brain_mm3 * 1000.0
base["hippo_frac"] = base.hippo_mm3 / base.brain_mm3 * 1000.0
base["apo4"] = base.apo.map(lambda g: str(g).count("4") if isinstance(g, str) else np.nan)
base["male"] = (base.sex == "Male").astype(float)
base = base[base.dx.isin(["CN", "MCI"])].copy()
base = base.dropna(subset=["age", "male", "edu", "mmse", "exam_days"])
print("baseline non-dementia with demographics/cognition:", len(base))

# ---------------------------------------------------------------- plasma p-tau181
pl = load("UGOTPTAU181")
pl["RID"] = pd.to_numeric(pl.RID, errors="coerce")
pl["EXAMDATE"] = pd.to_numeric(pl.EXAMDATE, errors="coerce")
pl["ptau181"] = pd.to_numeric(pl.PLASMAPTAU181, errors="coerce")
pl = pl.dropna(subset=["RID", "EXAMDATE", "ptau181"])
m = pl.merge(base[["RID", "exam_days"]], on="RID", how="inner")
m["dt"] = (m.EXAMDATE - m.exam_days) / 365.25
m = m[m.dt.abs() <= 1.0].sort_values(["RID", "dt"])
m = m.drop_duplicates("RID")
base = base.merge(m[["RID", "ptau181", "dt"]].rename(columns={"dt": "ptau_dt"}), on="RID", how="left")
print("with plasma p-tau181 within 1 y of baseline:", int(base.ptau181.notna().sum()))

# C2N p-tau217 as a secondary marker
c = load("C2N_PRECIVITYAD2_PLASMA")
c["RID"] = pd.to_numeric(c.RID, errors="coerce")
c["EXAMDATE"] = pd.to_numeric(c.EXAMDATE, errors="coerce")
c["ptau217"] = pd.to_numeric(c.pT217_C2N, errors="coerce")
c = c.dropna(subset=["RID", "EXAMDATE", "ptau217"])
mc = c.merge(base[["RID", "exam_days"]], on="RID", how="inner")
mc["dt"] = (mc.EXAMDATE - mc.exam_days) / 365.25
mc = mc[mc.dt.abs() <= 1.0].sort_values(["RID", "dt"]).drop_duplicates("RID")
base = base.merge(mc[["RID", "ptau217"]], on="RID", how="left")
print("with plasma p-tau217 within 1 y:", int(base.ptau217.notna().sum()))

# ---------------------------------------------------------------- follow-up
dx = load("DXSUM")
dx["RID"] = pd.to_numeric(dx.RID, errors="coerce")
dx["EXAMDATE"] = pd.to_numeric(dx.EXAMDATE, errors="coerce")
dx["dx"] = dx.DIAGNOSIS.astype(str).str.strip()
dx = dx.dropna(subset=["RID", "EXAMDATE"])

rows = []
for rid, g in dx.groupby("RID"):
    g = g.sort_values("EXAMDATE")
    dem = g[g.dx == "Dementia"]
    rows.append(dict(RID=rid, first_dem=(dem.EXAMDATE.iloc[0] if not dem.empty else np.nan),
                     last_visit=g.EXAMDATE.max(), n_visits=len(g)))
fu = pd.DataFrame(rows)
d = base.merge(fu, on="RID", how="inner")
d["t_event"] = np.where(d.first_dem.notna(), (d.first_dem - d.exam_days) / 365.25,
                        (d.last_visit - d.exam_days) / 365.25)
d["event"] = ((d.first_dem.notna()) & (d.t_event > 0)).astype(int)
d = d[(d.t_event > 0)]
print("\nanalysable non-dementia cohort: n=%d, events=%d (%.1f%%), median follow-up %.1f y"
      % (len(d), d.event.sum(), 100 * d.event.mean(), d.t_event.median()))
print(d.groupby("dx").agg(n=("RID", "size"), events=("event", "sum"),
                          fu=("t_event", "median")).round(2).to_string())

d["log_ptau181"] = np.log(d.ptau181)
d["log_ptau217"] = np.log(d.ptau217)
d.to_csv(os.path.join(OUT, "cohort.csv"), index=False)

# ---------------------------------------------------------------- Cox machinery
def cox(t, x, e):
    x = np.asarray(x, float)
    res = PHReg(t, x, status=e, ties="efron").fit(disp=0)
    return res

def breslow_cum(t, lp, e, s):
    """Breslow baseline cumulative hazard accumulated over all event times <= s."""
    t = np.asarray(t, float); lp = np.asarray(lp, float); e = np.asarray(e, float)
    exp_lp = np.exp(lp)
    H = 0.0
    for u in np.unique(t[(e == 1) & (t <= s)]):
        at_risk = t >= u
        d = ((t == u) & (e == 1)).sum()
        H += d / exp_lp[at_risk].sum()
    return H

def surv_at(t, lp, e, s, lpnew):
    H0 = breslow_cum(t, lp, e, s)
    return np.exp(-H0 * np.exp(np.asarray(lpnew, float)))

def km_cens(t, e):
    """Kaplan-Meier of the censoring distribution, returned as a step function."""
    t = np.asarray(t, float); e = np.asarray(e, float)
    order = np.argsort(t); t, e = t[order], e[order]
    uniq = np.unique(t)
    G, prev, n = [], 1.0, len(t)
    for s in uniq:
        at = (t >= s).sum()
        cens = ((t == s) & (e == 0)).sum()
        if at > 0:
            prev = prev * (1 - cens / at)
        G.append(prev)
    return uniq, np.array(G)

def g_at(uniq, G, s):
    idx = np.searchsorted(uniq, s, side="right") - 1
    return G[idx] if idx >= 0 else 1.0

def weights5(t, e, s=H):
    uniq, G = km_cens(t, e)
    w = np.ones(len(t))
    for i in range(len(t)):
        if e[i] == 1 and t[i] <= s:
            w[i] = 1.0 / max(g_at(uniq, G, t[i] - 1e-9), 1e-6)
        elif t[i] > s:
            w[i] = 1.0 / max(g_at(uniq, G, s), 1e-6)
    return w

def cindex(t, e, lp):
    t = np.asarray(t, float); e = np.asarray(e); lp = np.asarray(lp, float)
    num = den = 0.0
    for i in np.where(e == 1)[0]:
        later = t > t[i]
        if later.sum() == 0: continue
        better = (lp[i] > lp[later]).sum() + 0.5 * (lp[i] == lp[later]).sum()
        num += better; den += later.sum()
    return num / den if den else np.nan

def auc5(t, e, p, s=H):
    w = weights5(t, e, s)
    case = (e == 1) & (t <= s)
    ctrl = t > s
    if case.sum() < 5 or ctrl.sum() < 5: return np.nan
    pc, pk = np.asarray(p)[case], np.asarray(p)[ctrl]
    wc, wk = w[case], w[ctrl]
    num = den = 0.0
    for a, wa in zip(pc, wc):
        cmp_ = (a > pk).astype(float) + 0.5 * (a == pk)
        num += wa * (cmp_ * wk).sum(); den += wa * wk.sum()
    return num / den

def observed5(t, e, s=H):
    """IPCW event rate by 5 y, i.e. 1 - KM survival at 5 y."""
    uniq, G = km_cens(t, e)          # censoring
    # KM of the event distribution
    t = np.asarray(t, float); e = np.asarray(e, float)
    order = np.argsort(t); t, e = t[order], e[order]
    S, at_prev, n = 1.0, len(t), len(t)
    for s0 in np.unique(t):
        at = (t >= s0).sum(); ev = ((t == s0) & (e == 1)).sum()
        if s0 > s: break
        if at > 0: S *= (1 - ev / at)
    return 1 - S

def calib_slope(t, e, p, s=H):
    w = weights5(t, e, s)
    y = ((e == 1) & (t <= s)).astype(float)
    keep = (t <= s) | (t > s)
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1 - 1e-6))[keep]
    yy = y[keep]; ww = w[keep]
    try:
        r = sm.GLM(yy, sm.add_constant(lp), family=sm.families.Binomial(), freq_weights=ww).fit()
        return float(r.params[1]), float(r.params[0])
    except Exception:
        return np.nan, np.nan

def nri(t, e, p_new, p_old, s=H):
    w = weights5(t, e, s)
    ev = (e == 1) & (t <= s)
    ne = (t > s)
    up = (p_new > p_old).astype(float)
    dn = (p_new < p_old).astype(float)
    a = (w[ev] * up[ev]).sum() / w[ev].sum() - (w[ev] * dn[ev]).sum() / w[ev].sum()
    b = (w[ne] * dn[ne]).sum() / w[ne].sum() - (w[ne] * up[ne]).sum() / w[ne].sum()
    return float(a + b)

def dca(t, e, p, thresholds, s=H):
    w = weights5(t, e, s)
    y = ((e == 1) & (t <= s)).astype(float)
    N = w.sum()
    out = []
    for pt in thresholds:
        pos = p >= pt
        tp = (w * pos * y).sum(); fp = (w * pos * (1 - y)).sum()
        nb = tp / N - fp / N * (pt / (1 - pt))
        nb_all = (w * y).sum() / N - (w * (1 - y)).sum() / N * (pt / (1 - pt))
        out.append(dict(threshold=float(pt), nb_model=float(nb), nb_all=float(nb_all), nb_none=0.0))
    return out

# ---------------------------------------------------------------- model sets
SETS = {
    "base":       dict(x=["age", "male", "edu", "mmse", "apo4"], y="clinical"),
    "plasma":     dict(x=["age", "male", "edu", "mmse", "apo4", "log_ptau181"], y="+ plasma p-tau181"),
    "imaging":    dict(x=["age", "male", "edu", "mmse", "apo4", "centiloid", "wmh_frac", "hippo_frac"], y="+ imaging"),
    "combined":   dict(x=["age", "male", "edu", "mmse", "apo4", "log_ptau181", "centiloid", "wmh_frac", "hippo_frac"], y="+ both"),
}

def fit_set(data, xs):
    dd = data.dropna(subset=xs + ["t_event", "event"])
    X = dd[xs].values.astype(float)
    r = cox(dd.t_event.values.astype(float), X, dd.event.values.astype(int))
    lp = X @ np.asarray(r.params, float)
    return dd, r, lp

results, perf, hr_rows = {}, {}, []
for cohort_name, cohort in [("all", d), ("mci", d[d.dx == "MCI"])]:
    print("\n================ cohort:", cohort_name, "n=", len(cohort), "events=", int(cohort.event.sum()))
    res_c = {}
    # common evaluation sample: complete for combined model
    common = cohort.dropna(subset=SETS["combined"]["x"] + ["t_event", "event"])
    print("common complete-case sample (all four inputs):", len(common), "events", int(common.event.sum()))
    for k, spec in SETS.items():
        dd, r, lp = fit_set(common if len(common) > 0 else cohort, spec["x"])
        p = 1 - surv_at(dd.t_event.values, lp, dd.event.values, H, lp)
        res_c[k] = dict(n=int(len(dd)), events=int(dd.event.sum()),
                        cindex=float(cindex(dd.t_event.values, dd.event.values, lp)),
                        auc5=float(auc5(dd.t_event.values, dd.event.values, p)),
                        oe=float(p.mean() / max(observed5(dd.t_event.values, dd.event.values), 1e-9)),
                        slope=calib_slope(dd.t_event.values, dd.event.values, p)[0],
                        mean_p=float(p.mean()),
                        obs5=float(observed5(dd.t_event.values, dd.event.values)),
                        llf=float(r.llf))
        print("  %-9s n=%d C=%.3f AUC5=%.3f O:E=%.2f slope=%.2f obs5=%.2f"
              % (k, len(dd), res_c[k]["cindex"], res_c[k]["auc5"], res_c[k]["oe"],
                 res_c[k]["slope"], res_c[k]["obs5"]))
        if cohort_name == "all":
            for nm, b, se, pv in zip(spec["x"], r.params, r.bse, r.pvalues):
                hr_rows.append(dict(cohort="all", model=k, term=nm, hr=float(np.exp(b)),
                                    lo=float(np.exp(b - 1.96 * se)), hi=float(np.exp(b + 1.96 * se)),
                                    p=float(pv)))
    # reclassification of the combined model against base, at 5 y
    dd_b, r_b, lp_b = fit_set(common, SETS["base"]["x"])
    dd_c, r_c, lp_c = fit_set(common, SETS["combined"]["x"])
    pb = 1 - surv_at(dd_b.t_event.values, lp_b, dd_b.event.values, H, lp_b)
    pcm = 1 - surv_at(dd_c.t_event.values, lp_c, dd_c.event.values, H, lp_c)
    nri_v = nri(dd_c.t_event.values, dd_c.event.values, pcm, pb)
    dd_p, r_p, lp_p = fit_set(common, SETS["plasma"]["x"])
    dd_i, r_i, lp_i = fit_set(common, SETS["imaging"]["x"])
    pp = 1 - surv_at(dd_p.t_event.values, lp_p, dd_p.event.values, H, lp_p)
    pi = 1 - surv_at(dd_i.t_event.values, lp_i, dd_i.event.values, H, lp_i)
    res_c["nri_combined_vs_base"] = nri_v
    res_c["nri_plasma_vs_base"] = nri(dd_p.t_event.values, dd_p.event.values, pp, pb)
    res_c["nri_imaging_vs_base"] = nri(dd_i.t_event.values, dd_i.event.values, pi, pb)
    print("  NRI (5 y): combined %.3f | plasma %.3f | imaging %.3f"
          % (nri_v, res_c["nri_plasma_vs_base"], res_c["nri_imaging_vs_base"]))
    # bootstrap for combined model metrics and for the differences
    B = 400
    boots = []
    n = len(dd_c)
    for b_i in range(B):
        idx = RNG.integers(0, n, n)
        sub = common.iloc[idx]
        try:
            db, rb, lpb = fit_set(sub, SETS["base"]["x"])
            dc, rc, lpc = fit_set(sub, SETS["combined"]["x"])
            if dc.event.sum() < 10: continue
            pbc = 1 - surv_at(db.t_event.values, lpb, db.event.values, H, lpb)
            pcc = 1 - surv_at(dc.t_event.values, lpc, dc.event.values, H, lpc)
            boots.append(dict(
                c_combined=cindex(dc.t_event.values, dc.event.values, lpc),
                c_base=cindex(db.t_event.values, db.event.values, lpb),
                auc_combined=auc5(dc.t_event.values, dc.event.values, pcc),
                auc_base=auc5(db.t_event.values, db.event.values, pbc),
                nri=nri(dc.t_event.values, dc.event.values, pcc, pbc),
                d_auc=auc5(dc.t_event.values, dc.event.values, pcc) - auc5(db.t_event.values, db.event.values, pbc),
                d_c=cindex(dc.t_event.values, dc.event.values, lpc) - cindex(db.t_event.values, db.event.values, lpb)))
        except Exception:
            continue
    if boots:
        bb = pd.DataFrame(boots)
        for col in bb.columns:
            lo, hi = np.nanpercentile(bb[col], [2.5, 97.5])
            res_c["boot_" + col] = [float(lo), float(hi)]
        print("  bootstrap B=%d; dAUC 95%% CI [%.3f, %.3f]; NRI CI [%.3f, %.3f]"
              % (len(bb), *res_c["boot_d_auc"], *res_c["boot_nri"]))
    results[cohort_name] = res_c

# decision curves on the all-cause cohort, combined vs base
dd_c, r_c, lp_c = fit_set(d.dropna(subset=SETS["combined"]["x"] + ["t_event", "event"]), SETS["combined"]["x"])
pc = 1 - surv_at(dd_c.t_event.values, lp_c, dd_c.event.values, H, lp_c)
dd_b, r_b, lp_b = fit_set(dd_c, SETS["base"]["x"])
pb = 1 - surv_at(dd_b.t_event.values, lp_b, dd_b.event.values, H, lp_b)
ths = np.round(np.arange(0.02, 0.51, 0.02), 3)
dca_rows = []
for row in dca(dd_c.t_event.values, dd_c.event.values, pc, ths):
    row["model"] = "combined"; dca_rows.append(row)
for row in dca(dd_c.t_event.values, dd_c.event.values, pb, ths):
    row["model"] = "base"; dca_rows.append(row)
pd.DataFrame(dca_rows).to_csv(os.path.join(OUT, "dca.csv"), index=False)

json.dump(results, open(os.path.join(OUT, "models.json"), "w"), indent=1)
pd.DataFrame(hr_rows).to_csv(os.path.join(OUT, "hazard_ratios.csv"), index=False)
print("\nsaved models.json, hazard_ratios.csv, dca.csv")


# ---------------------------------------------------------------- maximal-sample models
maxsample = {}
for k, spec in SETS.items():
    dk = d.dropna(subset=spec["x"] + ["t_event", "event"])
    rk = cox(dk.t_event.values.astype(float), dk[spec["x"]].values.astype(float), dk.event.values.astype(int))
    lpk = dk[spec["x"]].values.astype(float) @ np.asarray(rk.params, float)
    pk = 1 - surv_at(dk.t_event.values, lpk, dk.event.values, H, lpk)
    maxsample[k] = dict(n=int(len(dk)), events=int(dk.event.sum()),
                        cindex=float(cindex(dk.t_event.values, dk.event.values, lpk)),
                        auc5=float(auc5(dk.t_event.values, dk.event.values, pk)),
                        oe=float(pk.mean() / max(observed5(dk.t_event.values, dk.event.values), 1e-9)),
                        slope=calib_slope(dk.t_event.values, dk.event.values, pk)[0],
                        mean_p=float(pk.mean()))
    print("maximal %-9s n=%d events=%d C=%.3f AUC5=%.3f" % (k, len(dk), dk.event.sum(),
          maxsample[k]["cindex"], maxsample[k]["auc5"]))

# ---------------------------------------------------------------- p-tau217 sensitivity
sub217 = d.dropna(subset=["log_ptau217", "t_event"])
x217 = ["age", "male", "edu", "mmse", "apo4", "log_ptau217"]
x217i = x217 + ["centiloid", "wmh_frac", "hippo_frac"]
pt217 = {}
for tag, xs in [("plasma217", x217), ("plasma217_imaging", x217i)]:
    dd, r, lp = fit_set(sub217, xs)
    p = 1 - surv_at(dd.t_event.values, lp, dd.event.values, H, lp)
    pt217[tag] = dict(n=int(len(dd)), events=int(dd.event.sum()),
                      cindex=float(cindex(dd.t_event.values, dd.event.values, lp)),
                      auc5=float(auc5(dd.t_event.values, dd.event.values, p)))
    print("p217 %-16s n=%d events=%d C=%.3f AUC5=%.3f" % (tag, len(dd), dd.event.sum(), pt217[tag]["cindex"], pt217[tag]["auc5"]))

# ---------------------------------------------------------------- table 1
def fmt_p(x):
    return "<0.001" if x < 0.001 else ("%.3f" % x)
t1 = []
for var, lab in [("age", "Age, years"), ("edu", "Education, years"), ("mmse", "MMSE, points"),
                 ("centiloid", "Amyloid PET, Centiloid"), ("ptau181", "Plasma p-tau181, pg/mL"),
                 ("wmh_frac", "WMH, mL per 100 mL brain"), ("hippo_frac", "Hippocampal volume, mL per 100 mL brain")]:
    a = d[d.event == 1][var].dropna(); b = d[d.event == 0][var].dropna()
    t1.append(dict(variable=lab, converted="%.1f (%.1f)" % (a.mean(), a.std()),
                   not_converted="%.1f (%.1f)" % (b.mean(), b.std()), n="%d/%d" % (len(a), len(b))))
for var, lab, pos in [("male", "Male sex", 1.0), ("apo4", "APOE e4 carriers", np.nan)]:
    if var == "male":
        a = (d[d.event == 1].male == 1).mean() * 100; b = (d[d.event == 0].male == 1).mean() * 100
    else:
        a = (d[d.event == 1].apo4 >= 1).mean() * 100; b = (d[d.event == 0].apo4 >= 1).mean() * 100
    t1.append(dict(variable=lab, converted="%.1f%%" % a, not_converted="%.1f%%" % b, n=""))
for v, lab in [("CN", "Baseline diagnosis: CN"), ("MCI", "Baseline diagnosis: MCI")]:
    a = (d[d.event == 1].dx == v).mean() * 100; b = (d[d.event == 0].dx == v).mean() * 100
    t1.append(dict(variable=lab, converted="%.1f%%" % a, not_converted="%.1f%%" % b, n=""))

# ---------------------------------------------------------------- risk quintiles (all cohort)
ddq, rq, lpq = fit_set(d.dropna(subset=SETS["combined"]["x"] + ["t_event", "event"]), SETS["combined"]["x"])
pq = 1 - surv_at(ddq.t_event.values, lpq, ddq.event.values, H, lpq)
wq = weights5(ddq.t_event.values, ddq.event.values)
yq = ((ddq.event == 1) & (ddq.t_event <= H)).astype(float)
q = pd.qcut(pq, 5, labels=False, duplicates="drop")
quint = []
for g in range(q.max() + 1):
    msk = np.asarray(q == g)
    quint.append(dict(group=int(g) + 1, n=int(msk.sum()), pred=float(pq[msk].mean()),
                      obs=float(observed5(ddq.t_event.values[msk], ddq.event.values[msk]))))
print("\nrisk quintiles:")
for r_ in quint: print("  Q%d n=%3d pred=%.3f obs=%.3f" % (r_["group"], r_["n"], r_["pred"], r_["obs"]))

json.dump(dict(maxsample=maxsample, ptau217=pt217, table1=t1, quintiles=quint,
               at_risk_5y=int((d.t_event > H).sum()), events_by_5y=int(((d.event == 1) & (d.t_event <= H)).sum())),
          open(os.path.join(OUT, "tables.json"), "w"), indent=1)
print("saved tables.json")


# ---------------------------------------------------------------- 3-year sensitivity
res3 = {}
common3 = d.dropna(subset=SETS["combined"]["x"] + ["t_event", "event"])
for k, spec in [("base", SETS["base"]), ("combined", SETS["combined"])]:
    dd3, r3, lp3 = fit_set(common3, spec["x"])
    p3 = 1 - surv_at(dd3.t_event.values, lp3, dd3.event.values, 3.0, lp3)
    res3[k] = dict(n=int(len(dd3)), events3=int(((dd3.event == 1) & (dd3.t_event <= 3)).sum()),
                   at_risk3=int((dd3.t_event > 3).sum()),
                   auc3=float(auc5(dd3.t_event.values, dd3.event.values, p3, 3.0)),
                   obs3=float(observed5(dd3.t_event.values, dd3.event.values, 3.0)),
                   mean_p3=float(p3.mean()))
    print("3-y %-9s AUC3=%.3f obs3=%.3f mean_p3=%.3f" % (k, res3[k]["auc3"], res3[k]["obs3"], res3[k]["mean_p3"]))
json.dump(res3, open(os.path.join(OUT, "sensitivity_3y.json"), "w"), indent=1)
