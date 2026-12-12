import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

OUT = os.environ.get("RESULTS_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
FIG = os.environ.get("FIGURE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "figures"))
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out",
    "figure.dpi": 300, "savefig.dpi": 300,
})
C1, C2, C3, C4 = "#1b3a5c", "#c0392b", "#7f8c8d", "#2e86ab"

models = json.load(open(os.path.join(OUT, "models.json")))
tabs = json.load(open(os.path.join(OUT, "tables.json")))
cohort = pd.read_csv(os.path.join(OUT, "cohort.csv"))


def km_curve(t, e):
    order = np.argsort(t)
    t, e = np.asarray(t)[order], np.asarray(e)[order]
    n = len(t)
    surv, at_risk, s = [], [], 1.0
    out_t, out_s = [0.0], [1.0]
    i = 0
    while i < n:
        ti = t[i]
        d = int(((t == ti) & (e == 1)).sum())
        c = int(((t == ti) & (e == 0)).sum())
        if d > 0:
            s *= 1 - d / (n - i)
            out_t.append(ti); out_s.append(s)
        i += d + c
    return np.array(out_t), np.array(out_s)


# ---------------------------------------------------------------- Figure 1
fig, ax = plt.subplots(figsize=(3.5, 3.0))
for dx, col, lab in [("CN", C1, "Cognitively normal (n = 1 204)"),
                     ("MCI", C2, "Mild cognitive impairment (n = 1 283)")]:
    sub = cohort[cohort.dx == dx]
    t, s = km_curve(sub.t_event.values, sub.event.values)
    ax.step(t, 1 - s, where="post", color=col, lw=1.4, label=lab)
ax.set_xlim(0, 10); ax.set_ylim(0, 1.0)
ax.set_xlabel("Years since baseline")
ax.set_ylabel("Cumulative incidence of dementia")
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.axvline(5, ls=":", lw=0.8, color="k")
ax.text(4.75, 0.16, "5-year\nhorizon", fontsize=7.0, color="k", ha="right")
ax.legend(frameon=False, fontsize=7.4, loc="upper left", bbox_to_anchor=(0.0, 1.02))
ax.set_title("A  Dementia incidence by baseline diagnosis", loc="left", fontsize=8.5, fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "Figure1_cumulative_incidence.png"), bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- Figure 2
q = pd.DataFrame(tabs["quintiles"])
fig, ax = plt.subplots(figsize=(3.5, 3.2))
lim = max(q.pred.max(), q.obs.max()) * 1.12
ax.plot([0, lim], [0, lim], ls="--", lw=0.9, color=C3, label="Perfect calibration")
ax.plot(q.pred, q.obs, "o-", color=C1, lw=1.2, ms=5, mfc="white", mew=1.2, label="Combined model (quintiles)")
for _, r in q.iterrows():
    ax.annotate(f"Q{int(r.group)}", (r.pred, r.obs), textcoords="offset points", xytext=(5, -3), fontsize=7)
ax.set_xlabel("Predicted 5-year risk")
ax.set_ylabel("Observed 5-year risk (Kaplan-Meier)")
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.set_xlim(0, lim); ax.set_ylim(0, lim)
ax.legend(frameon=False, fontsize=7.2, loc="upper left")
ax.set_title("B  Calibration of the combined model", loc="left", fontsize=9, fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "Figure2_calibration.png"), bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- Figure 3
dca = pd.read_csv(os.path.join(OUT, "dca.csv"))
fig, ax = plt.subplots(figsize=(3.5, 3.0))
for mdl, col, lab in [("base", C3, "Clinical model"), ("combined", C1, "Plasma + imaging model")]:
    s = dca[dca.model == mdl].sort_values("threshold")
    ax.plot(s.threshold, s.nb_model, color=col, lw=1.4, label=lab)
s = dca[dca.model == "combined"].sort_values("threshold")
ax.plot(s.threshold, s.nb_all, color=C2, lw=1.0, ls="--", label="Treat all")
ax.axhline(0, color="k", lw=0.8, ls=":", label="Treat none")
ax.set_xlim(0.02, 0.40); ax.set_ylim(min(-0.02, s.nb_model.min()), s.nb_model.max() * 1.15)
ax.set_xlabel("Risk threshold for intervention")
ax.set_ylabel("Net benefit")
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
ax.legend(frameon=False, fontsize=7.0, loc="upper right")
ax.set_title("C  Decision-curve analysis at 5 years", loc="left", fontsize=9, fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(FIG, "Figure3_dca.png"), bbox_inches="tight")
plt.close(fig)

print("figures written to", FIG)
for f in sorted(os.listdir(FIG)):
    print(" ", f, os.path.getsize(os.path.join(FIG, f))
          )
