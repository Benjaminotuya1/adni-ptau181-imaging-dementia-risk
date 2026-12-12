"""Merge the ADNIMERGE2 tables already on this machine into one subject-level
baseline cohort, and report which modalities actually overlap.

FreeSurfer appears in three tables with different visit codes (sc / scmri / bl),
so they are stacked and the earliest scan per subject is kept.
"""
import os, re, warnings, json
from datetime import datetime
warnings.filterwarnings("ignore")
import rdata, pandas as pd, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.environ.get("ADNI_DIR", os.path.join(HERE, "..", "ADNI", "data"))
OUT = os.environ.get("WORK_DIR", os.path.join(HERE, ".."))
os.makedirs(OUT, exist_ok=True)

def load(name):
    d = rdata.read_rda(os.path.join(D, name + ".rda"))
    return list(d.values())[0]

def num(s):
    return pd.to_numeric(s, errors="coerce")

EPOCH = datetime(1970, 1, 1)
def days(y, m):
    try:
        return (datetime(int(y), int(m), 15) - EPOCH).days
    except Exception:
        return np.nan

VIS_ORDER = {"sc": 0, "scmri": 0, "bl": 0, "m00": 0, "m03": 1, "m06": 2,
             "m12": 3, "m24": 4, "m36": 5, "m48": 6, "m60": 7, "m72": 8}

# ------------------------------------------------------------------ structure names
dic = load("DATADIC")
fs_dic = dic[dic["FLDNAME"].astype(str).str.match(r"^ST\d{2,3}(SV|TA|CV|SA|TS)$", na=False)]
name_map = {}
for f, t in zip(fs_dic["FLDNAME"].astype(str), fs_dic["TEXT"].astype(str)):
    t = re.sub(r"^(Volume \(WM Parcellation\) of|Cortical Thickness Average of|"
               r"Cortical Thickness Standard Deviation of|Cortical Surface Area of|"
               r"Cortical Volume of)\s*", "", t)
    name_map[f] = t.strip().replace(" ", "_")

# ------------------------------------------------------------------ demographics
dem = load("PTDEMOG")
dem["RID"] = num(dem["RID"])
dem = dem.assign(_v=dem["VISCODE2"].astype(str).map(VIS_ORDER).fillna(9)).sort_values("_v").drop_duplicates("RID")
dob = dem["PTDOB"].astype(str).str.extract(r"(\d{2})/(\d{4})")
dob_days = [days(y, m) for m, y in zip(dob[0], dob[1])]
dem = pd.DataFrame({"RID": dem["RID"].values, "sex": dem["PTGENDER"].astype(str).str.strip().values,
                    "edu": num(dem["PTEDUCAT"]).values, "dob_days": dob_days})

# ------------------------------------------------------------------ diagnosis + exam date
dx = load("DXSUM")
dx["RID"] = num(dx["RID"]); dx["EXAMDATE"] = num(dx["EXAMDATE"])
dx["_v"] = dx["VISCODE2"].astype(str).map(VIS_ORDER).fillna(9)
dx = dx.sort_values(["RID", "_v"]).drop_duplicates("RID")
dx = pd.DataFrame({"RID": dx["RID"].values, "dx": dx["DIAGNOSIS"].astype(str).str.strip().values,
                   "exam_days": dx["EXAMDATE"].values, "_v": dx["_v"].values})

# ------------------------------------------------------------------ FreeSurfer (stacked)
frames = []
for tbl in ["UCSFFSX7", "UCSFFSX51", "UCSFFSX"]:
    v = load(tbl)
    v["RID"] = num(v["RID"])
    vc = v["VISCODE2"].astype(str) if "VISCODE2" in v.columns else v["VISCODE"].astype(str)
    v["_v"] = vc.map(VIS_ORDER).fillna(9)
    thick = [c for c in v.columns if re.match(r"^ST\d{2,3}TA$", c)]
    keep = v[["RID", "_v"] + thick].copy()
    for c in thick:
        keep[c] = num(keep[c])
    keep["src"] = tbl
    frames.append(keep)
fs_all = pd.concat(frames, ignore_index=True)
fs_all = fs_all.dropna(subset=[c for c in fs_all.columns if re.match(r"^ST\d{2,3}TA$", c)], how="all")
fs_all = fs_all.sort_values(["RID", "_v"]).drop_duplicates("RID")
thick_cols = [c for c in fs_all.columns if re.match(r"^ST\d{2,3}TA$", c)]
fs_df = fs_all[["RID", "src"] + thick_cols].rename(columns={c: "thk__" + name_map.get(c, c) for c in thick_cols})
print(f"FreeSurfer thickness: {len(thick_cols)} regions, {len(fs_df)} subjects")

# ------------------------------------------------------------------ WMH
wmh = load("UCD_WMH")
wmh["RID"] = num(wmh["RID"])
wmh = pd.DataFrame({"RID": wmh["RID"].values, "wmh_mm3": num(wmh["TOTAL_WMH"]).values,
                    "hippo_mm3": num(wmh["TOTAL_HIPPO"]).values, "brain_mm3": num(wmh["TOTAL_BRAIN"]).values,
                    "wmh_exam": num(wmh["EXAMDATE"]).values})
wmh = wmh.dropna(subset=["wmh_mm3"]).groupby("RID", as_index=False).median(numeric_only=True)

# ------------------------------------------------------------------ amyloid PET
amy = load("UCBERKELEY_AMY_6MM")
amy["RID"] = num(amy["RID"])
amy = pd.DataFrame({"RID": amy["RID"].values, "centiloid": num(amy["CENTILOIDS"]).values,
                    "amy_suvr": num(amy["SUMMARY_SUVR"]).values})
amy = amy.dropna(subset=["centiloid"]).groupby("RID", as_index=False).median(numeric_only=True)

# ------------------------------------------------------------------ CSF
csf = load("UPENNBIOMK_ROCHE_ELECSYS")
csf["RID"] = num(csf["RID"])
csf = pd.DataFrame({"RID": csf["RID"].values, "csf_ptau": num(csf["PTAU"]).values,
                    "csf_ab42": num(csf["ABETA42"]).values, "csf_tau": num(csf["TAU"]).values})
csf = csf.dropna(subset=["csf_ptau", "csf_ab42"]).groupby("RID", as_index=False).median(numeric_only=True)

# ------------------------------------------------------------------ cognition, baseline
mmse = load("MMSE")
mmse["RID"] = num(mmse["RID"]); mmse["_v"] = mmse["VISCODE2"].astype(str).map(VIS_ORDER).fillna(9)
mmse["MMSCORE"] = num(mmse["MMSCORE"])
mmse = mmse.dropna(subset=["MMSCORE"]).sort_values(["RID", "_v"]).drop_duplicates("RID")
mmse = pd.DataFrame({"RID": mmse["RID"].values, "mmse": mmse["MMSCORE"].values})

adas = load("ADAS")
adas["RID"] = num(adas["RID"]); adas["_v"] = adas["VISCODE2"].astype(str).map(VIS_ORDER).fillna(9)
adas["TOTAL13"] = num(adas["TOTAL13"])
adas = adas.dropna(subset=["TOTAL13"]).sort_values(["RID", "_v"]).drop_duplicates("RID")
adas = pd.DataFrame({"RID": adas["RID"].values, "adas13": adas["TOTAL13"].values})

# ------------------------------------------------------------------ ApoE
try:
    apo = load("APOERES")
    apo["RID"] = num(apo["RID"])
    vcol = "VISCODE2" if "VISCODE2" in apo.columns else "VISCODE"
    apo["_v"] = apo[vcol].astype(str).map(VIS_ORDER).fillna(9)
    apo = apo.sort_values(["RID", "_v"]).drop_duplicates("RID")
    apo = pd.DataFrame({"RID": apo["RID"].values, "apo": apo["GENOTYPE"].astype(str).values})
except Exception as e:
    print("APOE skipped:", e); apo = pd.DataFrame({"RID": [], "apo": []})

# ------------------------------------------------------------------ merge
df = dem.merge(dx, on="RID", how="inner")
for t in (fs_df, wmh, amy, csf, mmse, adas, apo):
    df = df.merge(t, on="RID", how="left")
df["age"] = (df["exam_days"] - df["dob_days"]) / 365.25
df.loc[(df["age"] < 40) | (df["age"] > 110), "age"] = np.nan

print("\nmerged:", df.shape)
print(df["dx"].value_counts().to_dict())
print(pd.crosstab(df["sex"], df["dx"]).to_string())
print("age: mean %.1f sd %.1f nonnull %d" % (df["age"].mean(), df["age"].std(), df["age"].notna().sum()))
print("apoE:", df["apo"].value_counts().to_dict())

mods = {"fsx": df[[c for c in df.columns if c.startswith("thk__")]].notna().any(axis=1),
        "wmh": df["wmh_mm3"].notna(), "amy": df["centiloid"].notna(),
        "csf": df["csf_ptau"].notna(), "mmse": df["mmse"].notna(), "adas": df["adas13"].notna()}
for k, v in mods.items():
    print(f"{k:5s} {v.sum():5d}")
allfs = mods["fsx"] & mods["wmh"] & mods["amy"] & mods["csf"] & mods["mmse"]
print(f"fsx+wmh+amy+csf+mmse: {allfs.sum()}")
allad = mods["fsx"] & mods["wmh"] & mods["amy"] & mods["csf"] & mods["adas"]
print(f"fsx+wmh+amy+csf+adas: {allad.sum()}")

df.to_csv(os.path.join(OUT, "adni_baseline_merged.csv"), index=False)
json.dump({"n": int(len(df)), "n_core": int(allfs.sum())}, open(os.path.join(OUT, "census.json"), "w"), indent=1)
print("\nsaved")
