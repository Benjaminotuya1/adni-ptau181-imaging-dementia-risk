# Plasma p-tau181 plus amyloid PET and MRI for five-year dementia risk in ADNI

Reproducibility repository for the manuscript:

> **Combining plasma phosphorylated tau 181 with amyloid positron emission tomography and magnetic
> resonance imaging improves five-year prediction of progression to dementia in non-demented older
> adults: a prospective cohort modelling study.**
> Benjamin G. Otuya, Department of Biomedical Engineering, Dalian University of Technology.
> Submitted to the *International Journal of Geriatric Psychiatry* (Original Paper).

## What this repository contains, and what it does not

It contains **all analysis code** and the **aggregate result files** that every table, figure and
number in the manuscript is derived from. It does **not** contain participant-level data. ADNI data
are third-party records: they are available to qualified investigators on application through the
ADNI data portal (<https://adni.loni.usc.edu>), and the ADNI data use agreement prohibits
redistribution. The repository therefore ships the pipeline plus aggregate outputs, not the cohort.

## Pipeline

| Step | Script | Reads | Writes |
|---|---|---|---|
| 1. Cohort assembly | `code/build_cohort.py` | `ADNIMERGE2/data/*.rda` | `adni_baseline_merged.csv` |
| 2. Modelling | `code/analysis_ijgp.py` | step 1 output + `*.rda` | `cohort.csv`, `models.json`, `tables.json`, `hazard_ratios.csv`, `dca.csv`, `sensitivity_3y.json` |
| 3. Figures | `code/figures_ijgp.py` | `models.json`, `tables.json`, `dca.csv`, `cohort.csv` | Figures 1–3 (PNG, 300 dpi) |
| 4. Sequencing and discordance | `code/triage_analyses.py`, `code/triage_grid.py` | `cohort.csv` | `triage.json` (PET-free model, staged policy, discordance cells) |

Paths are read from environment variables with defaults relative to the script location:

```
ADNI_DIR   directory holding the ADNIMERGE2 .rda files   (default: ../ADNI/data)
WORK_DIR   directory for derived tabular output          (default: ..)
OUT_DIR    directory for result files                    (default: ../results)
```

Run:

```bash
pip install -r requirements.txt
python code/build_cohort.py      # needs ADNI_DIR
python code/analysis_ijgp.py     # needs WORK_DIR pointing at the folder with adni_baseline_merged.csv
python code/figures_ijgp.py
python code/triage_analyses.py   # PET-free model, triage simulation, discordance audit
python code/triage_grid.py       # cut-point grid, kappa, Greenwood intervals
```

Python 3.11 with numpy 2.x, pandas 3.x, scipy 1.18, statsmodels 0.15, rdata 1.1 and matplotlib 3.11
was used for the reported run. All random draws are seeded (`20261212`).

## Design in one paragraph

2,487 non-demented ADNI participants (1,204 cognitively normal, 1,283 with mild cognitive impairment;
449 incident dementia cases) were followed for a median of 2.97 years. Four nested cause-specific Cox
models — clinical, clinical + plasma p-tau181, clinical + amyloid PET Centiloid/white matter
hyperintensity/hippocampal volume, and all four — were fitted and evaluated in the same complete-case
sample (n = 725, 153 events) so that comparisons are paired rather than between different subsets.
Discrimination used Harrell's C and an inverse-probability-of-censoring-weighted five-year AUC;
calibration used observed-to-expected ratio, calibration slope and Kaplan-Meier quintiles; incremental
value used continuous net reclassification improvement; clinical usefulness used decision-curve
analysis, with Harrell optimism correction by 300-sample bootstrap. All intervals are 400-sample
bootstrap percentile intervals unless stated otherwise.

## Aggregate results (as reported)

| Model | n | Events | C-index | Optimism-corrected C | 5-year AUC | O:E | Slope |
|---|---|---|---|---|---|---|
| Clinical | 725 | 153 | 0.740 | 0.732 | 0.786 | 1.04 | 1.02 |
| + plasma p-tau181 | 725 | 153 | 0.775 | 0.766 | 0.816 | 1.04 | 0.97 |
| + imaging | 725 | 153 | 0.826 | 0.820 | 0.857 | 1.02 | 0.94 |
| + both | 725 | 153 | 0.833 | 0.823 | 0.864 | 1.03 | 0.91 |

- ΔC over clinical: 0.093 (95% CI 0.062–0.129), 0.091 after optimism correction; ΔAUC: 0.078
  (0.036–0.131); NRI 0.92 (0.70–1.16).
- Harrell optimism correction (300 resamples, `code/check_optimism.py` → `results/optimism.json`):
  mean optimism 0.01 for C and AUC, so the ordering and the increment survive correction.
- White matter hyperintensity added no independent hazard once age, MMSE, Centiloid and hippocampal
  volume were in the model (HR 1.00, 0.98–1.02): the imaging gain came from amyloid and atrophy.
- MCI subgroup (n = 438, 134 events): 0.712 → 0.805; AUC 0.762 → 0.846; NRI 0.93 (0.69–1.17).
- Five-year incidence: 1.2% (0.4–2.1) in CN, 41.2% (37.6–44.7) in MCI (Greenwood intervals).
- Proportional hazards: no marked departure for p-tau181, Centiloid or WMH; mild time-varying effects
  for age, MMSE and hippocampal volume (`results/ph_test.json`).
- Plasma p-tau217 (C2N) was not analysable: 191 participants, one event. Reported as a limitation.

## Sequencing and discordance (Table 3)

- PET-free model (clinical + WMH + hippocampal volume + plasma p-tau181, no Centiloid): C-index 0.811,
  five-year AUC 0.849, against 0.833 and 0.864 for the full model; paired bootstrap difference in C
  0.022 (95% CI 0.006–0.039). MRI without plasma: 0.785 and 0.828. Amyloid PET is therefore not
  redundant.
- Two-stage policy: a plasma-first gate referring only participants at 8%–40% five-year risk avoided
  53.2% of PET requests (339 of 725), left 8 of 153 conversions (5.2%) below the gate, and preserved net
  benefit at 10%/20%/30% thresholds (0.111/0.070/0.055 versus 0.112/0.070/0.055). A 5%–40% gate avoided
  37.0% and left 3 conversions below the gate. The simulation is in-sample and illustrative, not a
  validated service evaluation.
- Discordance (plasma >20 pg/mL, Centiloid ≥25; agreement 67.3%, κ 0.33): negative/negative n = 329,
  23 events, 4.7% five-year risk, hippocampal volume 4.63; positive/negative n = 55, 4 events, 7.4%,
  4.62; negative/positive n = 182, 48 events, 22.1%, 4.48; positive/positive n = 159, 78 events, 47.3%,
  4.27. Risk and atrophy track amyloid positivity rather than isolated plasma elevation.

## Files

```
code/          build_cohort.py, analysis_ijgp.py, figures_ijgp.py, check_optimism.py,
               triage_analyses.py, triage_grid.py
results/       models.json, tables.json, hazard_ratios.csv, dca.csv,
               sensitivity_3y.json, ph_test.json, optimism.json, triage.json
figures/       Figure1_cumulative_incidence.png, Figure2_calibration.png,
               Figure3_dca.png, FigureS1_biomarker_distributions.png,
               FigureS2_loglog_ph.png
```

## Licence and contact

MIT licence for the code. Questions: Benjamin G. Otuya, `otuyabenjamin2000@gmail.com`,
ORCID 0009-0005-9583-6728.
