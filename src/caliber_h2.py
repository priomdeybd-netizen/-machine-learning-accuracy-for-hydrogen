# %% [markdown]
# # CALIBER-H2 (version 1.1.0): calibrated, explainable ML on a real open DFT dataset (no API key needed)
#
# **Data:** Martinez-Alonso, Vassilev-Galindo, Comer, Abild-Pedersen, Winther, Llorca, *Datasets of DFT adsorption energies of H and of O and OH on different pure metals and binary intermetallic compounds considering the application of elastic strains, and lists of candidates for screening*, Zenodo, DOI 10.5281/zenodo.10364546 (CC BY 4.0), published in *Catal. Sci. Technol.* 2024, 14, 3784. **Cite it if you use this notebook.**
#
# **Why this data:** the Catalysis-Hub API now returns 404/405 without a key, while this Zenodo release is a public download of the same group's calculations (plain JSON files, about 0.3 MB).
#
# **What this notebook adds on top of the original paper (your novelty):**
# 1. Honest validation: random split vs **leave-material-out** vs **leave-element-out**
# 2. **Conformal prediction** (calibrated error bars, with whole materials held out)
# 3. SHAP explanations, an out-of-distribution flag, and Pareto ranking with element abundance
# 4. A cross-check of your model against the authors' own random-forest screening list
#
# **Scientific scope (state this in your paper):** the data are for *metals and intermetallics*. H* is the HER descriptor. O* and OH* are shared by ORR and OER, but the absolute free energies in this dataset use their own DFT references, so this notebook ranks O/OH binding **relative to Pt(111)** (the authors' own criterion) and does **not** claim absolute OER overpotentials.

# %%
# !pip install -q xgboost shap requests scikit-learn pandas numpy matplotlib scipy

# %%
import re, json, math, os, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import mean_absolute_error
from sklearn.neighbors import NearestNeighbors
warnings.filterwarnings("ignore")

try:
    from xgboost import XGBRegressor
    def make_model():
        return XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.8, random_state=0, n_jobs=-1)
    MODEL_NAME = "XGBoost"
except Exception:
    from sklearn.ensemble import HistGradientBoostingRegressor
    def make_model():
        return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_depth=5, random_state=0)
    MODEL_NAME = "HistGradientBoosting (xgboost not installed)"
try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

CONFIG = dict(alpha=0.10, window_H=0.05, window_OX=0.20, seed=0, data_dir="data", out_dir="outputs")
os.makedirs(CONFIG["data_dir"], exist_ok=True); os.makedirs(CONFIG["out_dir"], exist_ok=True)
rng = np.random.default_rng(CONFIG["seed"])
print("Model:", MODEL_NAME, "| SHAP:", HAS_SHAP)

# %% [markdown]
# ## 1. Download the dataset (public Zenodo files)
# If the download fails (no internet in your runtime), upload the four JSON files from https://zenodo.org/records/10364546 into the `data` folder in Colab's left file panel and run the cell again.

# %%
ZENODO = "https://zenodo.org/records/10364546/files/{}?download=1"
FILES = {"H": "Dataset_Eads_H.json", "OX": "Dataset_Eads_O-OH.json",
         "scr_H": "Screening_RF_H.json", "scr_OX": "Screening_RF_O-OH.json"}

def get_file(name, required=True):
    path = os.path.join(CONFIG["data_dir"], name)
    if os.path.exists(path) and os.path.getsize(path) > 100:
        return path
    import requests
    try:
        r = requests.get(ZENODO.format(name), timeout=180, headers={"User-Agent": "caliber-h2/1.0"})
        r.raise_for_status()
        if not r.content.lstrip().startswith(b"{"):
            raise ValueError("not JSON (got: %r)" % r.content[:60])
        open(path, "wb").write(r.content)
        print("downloaded", name, len(r.content), "bytes")
        return path
    except Exception as e:
        msg = f"Could not download {name}: {str(e)[:150]}. Upload it manually to the '{CONFIG['data_dir']}' folder."
        if required:
            raise RuntimeError(msg)
        print("WARNING:", msg); return None

paths = {k: get_file(v, required=k in ("H", "OX")) for k, v in FILES.items()}
print(paths)

# %% [markdown]
# ## 2. Element table and features
# (Approximate element properties; composition statistics are added to the descriptors the authors already provide.)

# %%
_E = {  # sym: (Z, Pauling X, radius pm, group, period, crustal abundance ppm)
 "Li":(3,0.98,145,1,2,20),"Mg":(12,1.31,150,2,3,23300),"Ca":(20,1.00,180,2,4,41500),"Sc":(21,1.36,160,3,4,22),
 "Ti":(22,1.54,140,4,4,5650),"V":(23,1.63,135,5,4,120),"Cr":(24,1.66,140,6,4,102),"Mn":(25,1.55,140,7,4,950),
 "Fe":(26,1.83,140,8,4,56300),"Co":(27,1.88,135,9,4,25),"Ni":(28,1.91,135,10,4,84),"Cu":(29,1.90,135,11,4,60),
 "Zn":(30,1.65,135,12,4,70),"Ga":(31,1.81,130,13,4,19),"Y":(39,1.22,180,3,5,33),"Zr":(40,1.33,155,4,5,165),
 "Nb":(41,1.60,145,5,5,20),"Mo":(42,2.16,145,6,5,1.2),"Tc":(43,1.90,135,7,5,1e-9),"Ru":(44,2.20,130,8,5,0.001),
 "Rh":(45,2.28,135,9,5,0.001),"Pd":(46,2.20,140,10,5,0.015),"Ag":(47,1.93,160,11,5,0.075),"Cd":(48,1.69,155,12,5,0.15),
 "In":(49,1.78,155,13,5,0.25),"Sn":(50,1.96,145,14,5,2.3),"Ce":(58,1.12,185,3,6,66.5),"Pr":(59,1.13,185,3,6,9.2),
 "Nd":(60,1.14,185,3,6,41.5),"Sm":(62,1.17,185,3,6,7.05),"Tb":(65,1.10,175,3,6,1.2),"Dy":(66,1.22,175,3,6,5.2),
 "Sr":(38,0.95,200,2,5,370),"La":(57,1.10,195,3,6,39),
 "Hf":(72,1.30,155,4,6,3.0),"Ta":(73,1.50,145,5,6,2.0),"W":(74,2.36,135,6,6,1.25),"Re":(75,1.90,135,7,6,0.0007),
 "Os":(76,2.20,130,8,6,0.0015),"Ir":(77,2.20,135,9,6,0.001),"Pt":(78,2.28,135,10,6,0.005),"Au":(79,2.54,135,11,6,0.004),
 "Al":(13,1.61,125,13,3,82300),"Si":(14,1.90,110,14,3,282000),"P":(15,2.19,100,15,3,1050),"S":(16,2.58,100,16,3,350),
}
ELEM = {k: (v[0], v[1], v[2], v[3], v[4], math.log10(v[5])) for k, v in _E.items()}
PROPS = ["Z", "X", "r", "group", "period", "logabund"]

def parse_formula(s):
    comp = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*\.?\d*)", str(s)):
        if el not in ELEM:
            return None
        comp[el] = comp.get(el, 0.0) + (float(n) if n else 1.0)
    if not comp:
        return None
    t = sum(comp.values()); return {k: v / t for k, v in comp.items()}

def comp_feats(formula):
    comp = parse_formula(formula)
    if comp is None:
        return None
    els = list(comp); w = np.array([comp[e] for e in els]); f = {}
    for i, p in enumerate(PROPS):
        v = np.array([ELEM[e][i] for e in els], float); m = float((w * v).sum())
        f[f"{p}_mean"] = m; f[f"{p}_std"] = float(np.sqrt((w * (v - m) ** 2).sum()))
        f[f"{p}_min"], f[f"{p}_max"] = float(v.min()), float(v.max())
    A, B = els[0], els[1] if len(els) > 1 else els[0]
    f.update(n_el=len(els), frac_A=comp[A], Z_A=ELEM[A][0], X_A=ELEM[A][1], Z_B=ELEM[B][0], X_B=ELEM[B][1])
    return f

def site_feats(site):
    s = str(site); low = s.lower()
    base = ["longbridge", "shortbridge", "bridge", "ontop", "threefold", "hollow", "fcc", "hcp"]
    b = next((x for x in base if low.startswith(x)), "other")
    tail = "".join(re.findall(r"[AB]+", s)); nA, nB = tail.count("A"), tail.count("B")
    f = {f"site_{x}": int(b == x) for x in base}
    f.update(site_nA=nA, site_nB=nB, site_fracA=(nA / (nA + nB)) if nA + nB else -1.0, site_diss=int("-d" in low))
    return f

def norm(c): return re.sub(r"[^a-z0-9]", "", str(c).lower())
DESC = dict(strain="biaxialstrain", psi="psi", outA="outerelectronsa", outB="outerelectronsb",
            vol="unitcellvolume", wen="wen", wie="wie", war="war", gcn="gcn")

def read_split_json(path):
    return pd.read_json(path, orient="split")

def build_table(df, default_ads=None):
    cols = {norm(c): c for c in df.columns}
    def find(*keys):
        return next((cols[k] for k in keys if k in cols), None)
    c_mat, c_site = find("material"), find("bindingsite", "site")
    if not c_mat or not c_site:
        raise ValueError(f"Need Material and Binding site columns. Found: {list(df.columns)}")
    # the Zenodo files use slightly different names in the dataset and screening files
    alias = dict(strain=("biaxialstrain", "strain"), psi=("psi",), outA=("outerelectronsa", "sa"), outB=("outerelectronsb", "sb"),
                 vol=("unitcellvolume", "cellvolume"), wen=("wen",), wie=("wie",), war=("war",), gcn=("gcn",))
    dcol = {k: find(*v) for k, v in alias.items()}
    absent = [k for k, v in dcol.items() if v is None]
    if absent:
        print("NOTE: descriptor columns not found, filled with NaN:", absent)
    ads_col = find("adsorbate")
    ey = next((cols[k] for k in cols if k.startswith("eads") and not k.endswith("rf")), None)
    yrf = next((cols[k] for k in cols if k.startswith("eads") and k.endswith("rf")), None)
    rows, meta = [], []
    for i, r in df.iterrows():
        cf = comp_feats(r[c_mat])
        if cf is None:
            continue
        ads = str(r[ads_col]) if ads_col else default_ads
        f = {**cf, **site_feats(r[c_site])}
        for k, c in dcol.items():
            f[k] = float(r[c]) if c else np.nan
        for a in ["H", "O", "OH"]:
            f[f"ads_{a}"] = int(ads == a)
        rows.append(f)
        meta.append(dict(material=r[c_mat], ads=ads, site=r[c_site], strain=float(r[dcol["strain"]]) if dcol["strain"] else 0.0,
                         y=float(r[ey]) if ey else np.nan, y_rf=float(r[yrf]) if yrf else np.nan))
    n_drop = len(df) - len(rows)
    if n_drop:
        print(f"NOTE: dropped {n_drop} rows with elements missing from the element table")
    return pd.DataFrame(rows), pd.DataFrame(meta)

TAB = {}
for fam, key, dads in [("H", "H", "H"), ("OX", "OX", None)]:
    X_, M_ = build_table(read_split_json(paths[key]), default_ads=dads)
    TAB[fam] = (X_, M_)
    print(fam, X_.shape, "| materials:", M_.material.nunique(), "| adsorbates:", M_.ads.value_counts().to_dict(),
          "| E range: %.2f to %.2f eV" % (M_.y.min(), M_.y.max()))
TAB["OX"][1].head()

# %% [markdown]
# ## 3. Honest validation
# The dataset has several rows per material (sites and strains). A random split lets the same material appear in train and test, which is **optimistic**. We compare it with leaving whole materials out, and with leaving every material that contains an element out.

# %%
def fit_predict(X, y, tr, te):
    m = make_model(); m.fit(X.iloc[tr], y[tr]); return m.predict(X.iloc[te])

RES, OOF = {}, {}
for fam, (X, M) in TAB.items():
    y = M.y.values; g = M.material.values
    oof = {}
    p = np.zeros(len(y))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X): p[te] = fit_predict(X, y, tr, te)
    oof["random split"] = p
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g): p[te] = fit_predict(X, y, tr, te)
    oof["leave-material-out"] = p
    els = [set(parse_formula(m)) for m in M.material]
    cnt = pd.Series([e for s in els for e in s]).value_counts()
    p = np.full(len(y), np.nan); n_used = 0
    for el in [e for e in cnt.index if cnt[e] >= 25][:14]:
        te = np.array([el in s for s in els]); tr = ~te
        if tr.sum() < 100: continue
        pe = fit_predict(X, y, np.where(tr)[0], np.where(te)[0]); n_used += 1
        p[te] = np.where(np.isnan(p[te]), pe, (p[te] + pe) / 2)
    oof["leave-element-out"] = p
    OOF[fam] = oof
    RES[fam] = {k: float(mean_absolute_error(y[~np.isnan(v)], v[~np.isnan(v)])) for k, v in oof.items()}
    RES[fam]["predict-the-mean baseline"] = float(mean_absolute_error(y, np.full(len(y), y.mean())))
print(pd.DataFrame(RES).round(3).rename_axis("MAE (eV)"))

fig, ax = plt.subplots(2, 3, figsize=(14, 8.4))
for r, (fam, oof) in enumerate(OOF.items()):
    y = TAB[fam][1].y.values
    for c, (k, v) in enumerate(oof.items()):
        ok = ~np.isnan(v); a = ax[r, c]; a.scatter(y[ok], v[ok], s=6, alpha=.4)
        lim = [y.min(), y.max()]; a.plot(lim, lim, "k--", lw=1)
        a.set_title(f"{'H' if fam == 'H' else 'O/OH'}: {k}\nMAE={RES[fam][k]:.3f} eV"); a.set_xlabel("DFT E_ads (eV)"); a.set_ylabel("predicted (eV)")
plt.tight_layout(); plt.savefig(f"{CONFIG['out_dir']}/fig1_generalisation.png", dpi=600); plt.show()


# %% [markdown]
# ## 4. Data-quality audit: suspect DFT entries
# Rows whose out-of-fold prediction (leaving the **whole material** out) is wrong by a very large amount are either genuinely unusual chemistry **or erroneous calculations** (for example an OH adsorption energy of +5 eV next to an O energy of -2.6 eV on the same surface). Check them against the original calculations. With `drop_suspect=True` they are excluded from calibration and screening (validation in section 3 always uses all data).

# %%
CONFIG["drop_suspect"] = True
SUSP, TAB_CLEAN = {}, {}
for fam, (X, M) in TAB.items():
    D = M.copy(); D["pred_oof"] = OOF[fam]["leave-material-out"]; D["residual"] = D.y - D.pred_oof
    thr_abs = max(0.8, 4 * RES[fam]["leave-material-out"])
    S_ = D[D.residual.abs() > thr_abs].sort_values("residual", key=lambda s: -s.abs())
    SUSP[fam] = S_; S_.round(3).to_csv(f"{CONFIG['out_dir']}/suspect_entries_{fam}.csv", index=False)
    keep = ~D.index.isin(S_.index)
    TAB_CLEAN[fam] = (X[keep].reset_index(drop=True), M[keep].reset_index(drop=True))
    print(f"[{fam}] {len(S_)} of {len(D)} rows have |residual| > {thr_abs:.2f} eV. Largest:")
    print(S_.head(8)[["material", "ads", "site", "strain", "y", "pred_oof", "residual"]].round(2).to_string(index=False))

# %% [markdown]
# ## 5. Conformal prediction with distance-aware (adaptive) error bars
# Residuals come from out-of-fold predictions with whole materials held out (cross-conformal). Errors are larger for chemistry far from the training set, so two half-widths are calibrated: one for materials near the training set, one for materials far from it. The 90% guarantee is kept, with tighter bars where the model is on familiar ground.

# %%
ALL_MATS = sorted(set().union(*[set(TAB[f][1].material) for f in TAB]))
MAT_DF = pd.DataFrame({m: comp_feats(m) for m in ALL_MATS}).T
MAT_COLS = list(MAT_DF.columns); MU, SD = MAT_DF.mean(), MAT_DF.std().replace(0, 1)
_VC = {}
def vec(m):
    if m not in _VC:
        _VC[m] = ((pd.Series(comp_feats(m))[MAT_COLS] - MU) / SD).values.astype(float)
    return _VC[m]

def nn_to(materials, ref, exclude_self=True):
    refl = sorted(ref); R = np.array([vec(m) for m in refl]); out = []
    for m in materials:
        d = np.linalg.norm(R - vec(m), axis=1)
        if exclude_self:
            d = d[[r != m for r in refl]]
        out.append(d.min() if len(d) else np.inf)
    return np.array(out)

def conformal_q(res, alpha):
    k = min(math.ceil((len(res) + 1) * (1 - alpha)), len(res)); return float(np.sort(res)[k - 1])

def run_conformal(TABx, label):
    """Cross-conformal with whole-material folds: residuals come from out-of-fold predictions on ALL materials (more data than a single split)."""
    MODELS, QS, COVER, TRAIN = {}, {}, {}, {}
    for fam, (X, M) in TABx.items():
        y = M.y.values; g = M.material.values
        oof = np.zeros(len(y)); dist = np.zeros(len(y))
        for tr, te in GroupKFold(5).split(X, y, g):
            m = make_model(); m.fit(X.iloc[tr], y[tr]); oof[te] = m.predict(X.iloc[te])
            trm = set(g[tr]); dm = {mm: nn_to([mm], trm, exclude_self=False)[0] for mm in set(g[te])}
            dist[te] = [dm[x] for x in g[te]]
        res = np.abs(y - oof); thr = float(np.median(dist)); near = dist <= thr
        Q_all = conformal_q(res, CONFIG["alpha"]); Qn = conformal_q(res[near], CONFIG["alpha"]); Qf = conformal_q(res[~near], CONFIG["alpha"])
        # coverage check: repeatedly split MATERIALS into calibration/test halves, calibrate on one, test on the other
        mats = np.array(sorted(set(g))); cs, ca_ = [], []
        r_ = np.random.default_rng(CONFIG["seed"])
        for _ in range(200):
            half = set(r_.permutation(mats)[: len(mats) // 2]); inA = np.array([x in half for x in g])
            for A, B in [(inA, ~inA)]:
                tA = float(np.median(dist[A])); nA = A & (dist <= tA); fA = A & (dist > tA)
                qn, qf, qa = conformal_q(res[nA], CONFIG["alpha"]), conformal_q(res[fA], CONFIG["alpha"]), conformal_q(res[A], CONFIG["alpha"])
                qB = np.where(dist[B] <= tA, qn, qf)
                ca_.append(np.mean(res[B] <= qB)); cs.append(np.mean(res[B] <= qa))
        final = make_model(); final.fit(X, y)
        MODELS[fam] = final; TRAIN[fam] = set(g)
        QS[fam] = dict(global_Q=Q_all, near=Qn, far=Qf, dist_threshold=thr, oof_mae=float(res.mean()))
        COVER[fam] = dict(single_mean=float(np.mean(cs)), adaptive_mean=float(np.mean(ca_)), adaptive_sd=float(np.std(ca_)))
        print(f"[{label}] {fam}: single half-width {Q_all:.2f} eV (coverage {COVER[fam]['single_mean']:.1%}) | adaptive near {Qn:.2f} / far {Qf:.2f} eV "
              f"(coverage {COVER[fam]['adaptive_mean']:.1%} +/- {COVER[fam]['adaptive_sd']:.1%}; target {1-CONFIG['alpha']:.0%})")
    return MODELS, QS, COVER, TRAIN

RUN_ALL = run_conformal(TAB, "all data")
RUN_CLEAN = run_conformal(TAB_CLEAN, "cleaned")
MODELS, QS, COVER, TRAIN_MATS = RUN_CLEAN if CONFIG["drop_suspect"] else RUN_ALL
TAB_USED = TAB_CLEAN if CONFIG["drop_suspect"] else TAB
QS_ALL, COVER_ALL = RUN_ALL[1], RUN_ALL[2]

# %% [markdown]
# ## 6. SHAP explanations

# %%
if HAS_SHAP:
    for fam, (X, M) in TAB_USED.items():
        try:
            Xs = X.sample(min(1500, len(X)), random_state=0)
            sv = shap.TreeExplainer(MODELS[fam]).shap_values(Xs)
            shap.summary_plot(sv, Xs, show=False, max_display=14); plt.title(f"SHAP: {fam}")
            plt.tight_layout(); plt.savefig(f"{CONFIG['out_dir']}/fig2_shap_{fam}.png", dpi=600); plt.show()
            pd.Series(np.abs(sv).mean(0), index=X.columns).sort_values(ascending=False).head(15).to_csv(f"{CONFIG['out_dir']}/shap_{fam}.csv")
        except Exception as e:
            print("SHAP skipped for", fam, ":", e)
else:
    print("Install shap to enable this step.")


# %% [markdown]
# ## 7. Screening the authors' candidate list (Screening_RF files)
# * **HER:** |E_H - E_H(Pt)| <= 0.05 eV (the paper's window), with the probability that the true DFT value lies in the window.
# * **O/OH:** both E_O and E_OH within 0.20 eV of Pt(111), at the most stable site (the paper's window).
# * Out-of-distribution = nearest training material is farther than 95% of leave-one-material-out distances. Abundance = log10 crustal abundance of the rarest element.
# * Probabilities use the distance-aware half-widths from section 4 (candidates whose exact material is in the training data count as "near").

# %%
def overlap_prob(pred, Q, centre, w):
    lo, hi = np.maximum(pred - Q, centre - w), np.minimum(pred + Q, centre + w)
    return np.clip(hi - lo, 0, None) / (2 * Q)

def pt_ref(fam):
    M = TAB[fam][1]; out = {}
    for a in (["H"] if fam == "H" else ["O", "OH"]):
        s = M[(M.material == "Pt") & (M.strain == 0) & (M.ads == a)]
        out[a] = float(s.y.min()) if len(s) else np.nan
    return out
PT = {fam: pt_ref(fam) for fam in TAB}; print("Pt(111) DFT references (eV):", PT)

ALL_TRAIN = set().union(*TRAIN_MATS.values())
OOD_THR = float(np.quantile(nn_to(sorted(ALL_TRAIN), ALL_TRAIN), .95))
def cand_dist(mats):
    return np.array([0.0 if m in ALL_TRAIN else nn_to([m], ALL_TRAIN, exclude_self=False)[0] for m in mats])

SCR, AGREE = {}, {}
for fam, key in [("H", "scr_H"), ("OX", "scr_OX")]:
    if not paths.get(key):
        print(f"[{fam}] screening file not available; skipping."); continue
    Xc, Mc = build_table(read_split_json(paths[key]), default_ads="H" if fam == "H" else None)   # errors are shown, not hidden
    Xc = Xc.reindex(columns=TAB[fam][0].columns, fill_value=0)
    Mc["pred"] = MODELS[fam].predict(Xc)
    Mc["Q"] = np.where(cand_dist(Mc.material) <= QS[fam]["dist_threshold"], QS[fam]["near"], QS[fam]["far"])
    SCR[fam] = Mc
    ok = Mc.y_rf.notna()
    AGREE[fam] = dict(n=int(ok.sum()), mae_eV=float(mean_absolute_error(Mc.y_rf[ok], Mc.pred[ok])), pearson_r=float(np.corrcoef(Mc.y_rf[ok], Mc.pred[ok])[0, 1]))
    print(f"[{fam}] {len(Mc)} candidate rows, {Mc.material.nunique()} materials. Agreement with the authors' RF: "
          f"MAE={mean_absolute_error(Mc.y_rf[ok], Mc.pred[ok]):.3f} eV, Pearson r={np.corrcoef(Mc.y_rf[ok], Mc.pred[ok])[0,1]:.3f}")

tables = {}
if "H" in SCR:
    S = SCR["H"].copy(); S["dE_vs_Pt"] = S.pred - PT["H"]["H"]
    S["P_in_window"] = overlap_prob(S.pred.values, S.Q.values, PT["H"]["H"], CONFIG["window_H"])
    S["dG_H_approx"] = S.pred + 0.24   # + dZPE - T dS, relative to 1/2 H2 (approximate)
    tables["HER"] = S.loc[S.groupby(["material", "strain"]).dE_vs_Pt.apply(lambda s: s.abs().idxmin())]
if "OX" in SCR:
    S = SCR["OX"]; best = S.loc[S.groupby(["material", "strain", "ads"]).pred.idxmin()]
    pp = best.pivot_table(index=["material", "strain"], columns="ads", values="pred")
    pq = best.pivot_table(index=["material", "strain"], columns="ads", values="Q")
    P = pd.DataFrame({"O": pp["O"], "OH": pp["OH"], "O_Q": pq["O"], "OH_Q": pq["OH"]}).dropna().reset_index()
    P["dE_O"] = P.O - PT["OX"]["O"]; P["dE_OH"] = P.OH - PT["OX"]["OH"]
    P["dist_vs_Pt"] = np.maximum(P.dE_O.abs(), P.dE_OH.abs())
    P["P_in_window"] = (overlap_prob(P.O.values, P.O_Q.values, PT["OX"]["O"], CONFIG["window_OX"]) *
                        overlap_prob(P.OH.values, P.OH_Q.values, PT["OX"]["OH"], CONFIG["window_OX"]))
    tables["OX"] = P
for name, T in tables.items():
    d = cand_dist(T.material); T["nn_dist"] = d; T["OOD_flag"] = d > OOD_THR
    T["min_logabund"] = [min(ELEM[e][5] for e in parse_formula(m)) for m in T.material]
    T["rare_element_flag"] = T.min_logabund < -1     # rarer than about 0.1 ppm (precious metals)

def pareto(o):
    keep = np.ones(len(o), bool)
    for i in range(len(o)):
        if keep[i] and ((o <= o[i]).all(1) & (o < o[i]).any(1)).any(): keep[i] = False
    return keep

out = {}
if "HER" in tables:
    T = tables["HER"].copy(); T["abs_dE"] = T.dE_vs_Pt.abs(); T["pareto"] = pareto(np.c_[T.abs_dE, -T.min_logabund])
    T["rf_dE"] = T.y_rf - PT["H"]["H"]
    T["ours_in_window"] = T.dE_vs_Pt.abs() <= CONFIG["window_H"]; T["rf_in_window"] = T.rf_dE.abs() <= CONFIG["window_H"]
    T["both_in_window"] = T.ours_in_window & T.rf_in_window
    out["HER"] = T.sort_values("abs_dE")[["material", "strain", "site", "pred", "y_rf", "dE_vs_Pt", "rf_dE", "ours_in_window", "rf_in_window", "both_in_window", "P_in_window", "dG_H_approx", "min_logabund", "rare_element_flag", "OOD_flag", "pareto"]]
if "OX" in tables:
    T = tables["OX"].copy(); T["pareto"] = pareto(np.c_[T.dist_vs_Pt, -T.min_logabund])
    out["OX"] = T.sort_values("dist_vs_Pt")[["material", "strain", "O", "OH", "dE_O", "dE_OH", "dist_vs_Pt", "P_in_window", "min_logabund", "rare_element_flag", "OOD_flag", "pareto"]]
if "HER" in tables and "OX" in tables:
    both = tables["HER"].merge(tables["OX"], on=["material", "strain"], suffixes=("_H", "_OX"))
    both["bifunctional_score"] = np.maximum(both.dE_vs_Pt.abs() / CONFIG["window_H"], both.dist_vs_Pt / CONFIG["window_OX"])
    out["BOTH"] = both.sort_values("bifunctional_score")[["material", "strain", "dE_vs_Pt", "dist_vs_Pt", "P_in_window_H", "P_in_window_OX", "min_logabund_H", "rare_element_flag_H", "OOD_flag_H", "bifunctional_score"]]
for k, T in out.items():
    T.round(3).to_csv(f"{CONFIG['out_dir']}/candidates_{k}.csv", index=False)
    print(f"\n=== {k}: {len(T)} candidates, top 12 ==="); print(T.head(12).round(3).to_string(index=False))
assert out, "No candidate tables were produced. See the messages above."

# ---- consensus with the authors' own random forest (an independent model) ----
if "HER" in out:
    H_ = out["HER"]; npH = H_[~H_.rare_element_flag]
    print("\n##### HER: agreement between our model and the authors' RF (non-precious materials) #####")
    print("in window by our model :", sorted(npH[npH.ours_in_window].material.unique()))
    print("in window by authors' RF:", sorted(npH[npH.rf_in_window].material.unique()))
    print("in window by BOTH       :", sorted(npH[npH.both_in_window].material.unique()))
    print(npH[npH.both_in_window][["material", "strain", "site", "pred", "y_rf", "dE_vs_Pt", "rf_dE"]].round(3).to_string(index=False))
    npH.round(3).to_csv(f"{CONFIG['out_dir']}/consensus_HER_nonprecious.csv", index=False)

def ox_dist(df, col):
    rows = []
    for (m, st), g in df.groupby(["material", "strain"]):
        o = g[g.ads == "O"][col]; oh = g[g.ads == "OH"][col]
        if len(o) and len(oh):
            rows.append(dict(material=m, strain=st,
                             stable=max(abs(o.min() - PT["OX"]["O"]), abs(oh.min() - PT["OX"]["OH"])),
                             any_site=max((o - PT["OX"]["O"]).abs().min(), (oh - PT["OX"]["OH"]).abs().min())))
    return pd.DataFrame(rows)
if "OX" in SCR:
    A_ = ox_dist(SCR["OX"], "pred").rename(columns={"stable": "ours_stable_site", "any_site": "ours_any_site"})
    B_ = ox_dist(SCR["OX"], "y_rf").rename(columns={"stable": "rf_stable_site", "any_site": "rf_any_site"})
    CR = A_.merge(B_, on=["material", "strain"])
    CR["rare_element_flag"] = [min(ELEM[e][5] for e in parse_formula(m)) < -1 for m in CR.material]
    CR.round(3).to_csv(f"{CONFIG['out_dir']}/candidates_OX_criteria.csv", index=False)
    print("\n##### O/OH: materials within 0.20 eV of Pt for both O and OH, by criterion #####")
    print("stable site = lowest-energy site per adsorbate; any site = some site within the window per adsorbate (the original authors' tables list several sites)")
    for c in ["ours_stable_site", "ours_any_site", "rf_stable_site", "rf_any_site"]:
        w = CR[CR[c] <= CONFIG["window_OX"]]
        print(f"{c:18s}: {w.material.nunique():2d} materials | non-precious: {sorted(w[~w.rare_element_flag].material.unique())} | closest non-precious distance {CR[~CR.rare_element_flag][c].min():.2f} eV")
print("\n##### Non-precious shortlist (no element rarer than ~0.1 ppm, in-domain) #####")
for k in ["HER", "OX"]:
    if k in out:
        T = out[k]; T = T[(~T.rare_element_flag) & (~T.OOD_flag)]
        T.round(3).to_csv(f"{CONFIG['out_dir']}/candidates_{k}_nonprecious.csv", index=False)
        print(f"--- {k}: {len(T)} non-precious in-domain rows, top 10 ---"); print(T.head(10).round(3).to_string(index=False))
print("\nREMINDER: the model's error bars (several tenths of an eV) are larger than the screening windows (0.05 / 0.20 eV), "
      "so these are hypotheses for DFT verification, not confirmed catalysts.")

# %%
json.dump(dict(model=MODEL_NAME, dataset="Zenodo 10.5281/zenodo.10364546 (CC BY 4.0)", n_rows={f: int(len(TAB[f][1])) for f in TAB},
               n_materials={f: int(TAB[f][1].material.nunique()) for f in TAB}, mae=RES, conformal_used=QS, coverage_used=COVER, conformal_all_data=QS_ALL, coverage_all_data=COVER_ALL, dropped_suspect=CONFIG["drop_suspect"],
               n_suspect_entries={f: int(len(SUSP[f])) for f in SUSP}, agreement_with_authors_RF=AGREE, pt_reference_eV=PT, ood_threshold=OOD_THR),
          open(f"{CONFIG['out_dir']}/metrics.json", "w"), indent=2)
print(open(f"{CONFIG['out_dir']}/metrics.json").read())

# %% [markdown]
# ## 9. Robustness: other model families, repeated splits, bootstrap and learning curve
# Does the gap between random and material-level validation depend on the model? On how the folds are drawn? On the amount of data?
# This section uses only scikit-learn models (fixed seeds), so it is reproducible without XGBoost.

# %%
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROB = {
    "Ridge (linear)": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
    "Random forest": lambda: RandomForestRegressor(300, n_jobs=-1, random_state=0),
    "Extra trees": lambda: ExtraTreesRegressor(300, n_jobs=-1, random_state=0),
    "Gradient boosting (sklearn)": lambda: HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_depth=5, random_state=0),
}

def element_sets(M):
    els = [set(parse_formula(m)) for m in M.material]
    cnt = pd.Series([e for s_ in els for e in s_]).value_counts()
    return els, [e for e in cnt.index if cnt[e] >= 25][:14]

def three_schemes(make, X, y, g, els, test_els):
    Xf = X.fillna(0); res = {}
    p = np.zeros(len(y))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(Xf):
        m = make(); m.fit(Xf.iloc[tr], y[tr]); p[te] = m.predict(Xf.iloc[te])
    res["random"] = p
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(Xf, y, g):
        m = make(); m.fit(Xf.iloc[tr], y[tr]); p[te] = m.predict(Xf.iloc[te])
    res["material"] = p
    p = np.full(len(y), np.nan)
    for el in test_els:
        te = np.array([el in s_ for s_ in els]); tr = ~te
        if tr.sum() < 100: continue
        m = make(); m.fit(Xf[tr], y[tr]); pe = m.predict(Xf[te])
        p[te] = np.where(np.isnan(p[te]), pe, (p[te] + pe) / 2)
    res["element"] = p
    return res

rob_rows, ET_OOF = [], {}
for fam, (X, M) in TAB.items():
    y = M.y.values; g = M.material.values; els, test_els = element_sets(M)
    for name, make in ROB.items():
        r = three_schemes(make, X, y, g, els, test_els)
        if name == "Extra trees": ET_OOF[fam] = r
        mae = {k: float(mean_absolute_error(y[~np.isnan(v)], v[~np.isnan(v)])) for k, v in r.items()}
        rob_rows.append(dict(family=fam, model=name, **{f"MAE_{k}": mae[k] for k in mae},
                             ratio_material=mae["material"] / mae["random"], ratio_element=mae["element"] / mae["random"]))
    rob_rows.append(dict(family=fam, model="XGBoost (main model)", MAE_random=RES[fam]["random split"], MAE_material=RES[fam]["leave-material-out"],
                         MAE_element=RES[fam]["leave-element-out"], ratio_material=RES[fam]["leave-material-out"] / RES[fam]["random split"],
                         ratio_element=RES[fam]["leave-element-out"] / RES[fam]["random split"]))
ROBDF = pd.DataFrame(rob_rows); ROBDF.round(3).to_csv(f"{CONFIG['out_dir']}/robustness_models.csv", index=False)
print(ROBDF.round(3).to_string(index=False))

# repeated grouped cross-validation with different material-to-fold assignments (Extra trees)
rep_rows = []
for fam, (X, M) in TAB.items():
    y = M.y.values; g = M.material.values; Xf = X.fillna(0); ug = np.array(sorted(set(g)))
    maes = []
    for rep in range(10):
        perm = np.random.default_rng(rep).permutation(len(ug)); fold_of = {m_: perm[i] % 5 for i, m_ in enumerate(ug)}
        f = np.array([fold_of[m_] for m_ in g]); p = np.zeros(len(y))
        for k in range(5):
            tr, te = np.where(f != k)[0], np.where(f == k)[0]
            m = ROB["Extra trees"](); m.fit(Xf.iloc[tr], y[tr]); p[te] = m.predict(Xf.iloc[te])
        maes.append(mean_absolute_error(y, p))
    rep_rows.append(dict(family=fam, repeats=10, MAE_material_mean=np.mean(maes), MAE_material_sd=np.std(maes), MAE_random=float(mean_absolute_error(y, ET_OOF[fam]["random"]))))
REP = pd.DataFrame(rep_rows); REP.round(3).to_csv(f"{CONFIG['out_dir']}/robustness_repeats.csv", index=False); print(REP.round(3).to_string(index=False))

# bootstrap over materials: ratio of leave-material-out to random-split MAE (Extra trees)
rb = np.random.default_rng(0); boot_rows = []
for fam, (X, M) in TAB.items():
    y = M.y.values; g = M.material.values
    e_r = np.abs(y - ET_OOF[fam]["random"]); e_m = np.abs(y - ET_OOF[fam]["material"])
    D = pd.DataFrame(dict(g=g, er=e_r, em=e_m)).groupby("g").agg(er=("er", "sum"), em=("em", "sum"), n=("er", "size"))
    ratios = []
    for _ in range(2000):
        idx = rb.integers(0, len(D), len(D)); s_ = D.iloc[idx]
        ratios.append(s_.em.sum() / s_.er.sum())
    boot_rows.append(dict(family=fam, ratio=D.em.sum() / D.er.sum(), ci_low=np.quantile(ratios, .025), ci_high=np.quantile(ratios, .975)))
BOOT = pd.DataFrame(boot_rows); BOOT.round(3).to_csv(f"{CONFIG['out_dir']}/robustness_bootstrap.csv", index=False); print(BOOT.round(3).to_string(index=False))

# learning curve under leave-material-out (Extra trees)
lc_rows = []
for fam, (X, M) in TAB.items():
    y = M.y.values; g = M.material.values; Xf = X.fillna(0); ug = np.array(sorted(set(g)))
    for frac in [0.25, 0.5, 0.75, 1.0]:
        errs, ntr = [], []
        for rep in range(3):
            rr = np.random.default_rng(100 + rep); perm = rr.permutation(len(ug)); fold_of = {m_: perm[i] % 5 for i, m_ in enumerate(ug)}
            f = np.array([fold_of[m_] for m_ in g])
            for k in range(5):
                tr_m = [m_ for m_ in ug if fold_of[m_] != k]; keep = rr.choice(tr_m, max(3, int(round(frac * len(tr_m)))), replace=False)
                tr = np.where(np.isin(g, keep))[0]; te = np.where(f == k)[0]
                m = ROB["Extra trees"](); m.fit(Xf.iloc[tr], y[tr]); errs.append(mean_absolute_error(y[te], m.predict(Xf.iloc[te]))); ntr.append(len(keep))
        lc_rows.append(dict(family=fam, fraction=frac, n_train_materials=float(np.mean(ntr)), MAE=float(np.mean(errs)), sd=float(np.std(errs))))
LC = pd.DataFrame(lc_rows); LC.round(3).to_csv(f"{CONFIG['out_dir']}/learning_curve.csv", index=False); print(LC.round(3).to_string(index=False))

# figure
fig, ax = plt.subplots(2, 2, figsize=(7.0, 6.0))
names = list(ROB) + ["XGBoost (main model)"]; short = ["Ridge", "RF", "ET", "GB", "XGB"]
for j, fam in enumerate(["H", "OX"]):
    d = ROBDF[ROBDF.family == fam].set_index("model").loc[names]; x = np.arange(len(names)); w_ = 0.27
    for k, (col, lab) in enumerate([("MAE_random", "random"), ("MAE_material", "leave-material-out"), ("MAE_element", "leave-element-out")]):
        ax[0, j].bar(x + (k - 1) * w_, d[col].values, w_, label=lab)
    ax[0, j].set_xticks(x); ax[0, j].set_xticklabels(short, fontsize=7); ax[0, j].set_ylabel("MAE (eV)"); ax[0, j].set_title("H" if fam == "H" else "O/OH", fontsize=8)
    if j == 0: ax[0, j].legend(frameon=False, fontsize=6)
    l = LC[LC.family == fam]; ax[1, j].errorbar(l.n_train_materials, l.MAE, yerr=l.sd, marker="o", ms=3, capsize=2, label="leave-material-out")
    ax[1, j].axhline(float(ROBDF[(ROBDF.family == fam) & (ROBDF.model == "Extra trees")].MAE_random.iloc[0]), color="0.4", ls="--", lw=0.8, label="random split (all data)")
    ax[1, j].set_xlabel("training materials"); ax[1, j].set_ylabel("MAE (eV), extra trees")
    if j == 0: ax[1, j].legend(frameon=False, fontsize=6)
plt.tight_layout(); plt.savefig(f"{CONFIG['out_dir']}/fig4_robustness.png", dpi=600); plt.show()

# %% [markdown]
# ## 10. Additional checks requested during peer review (extra trees; scikit-learn only)
# These analyses answer reviewer questions and use extra trees (the model family of the original authors) so that they run without XGBoost:
# (a) how the validation gap depends on the number of entries per material; (b) conditional coverage of the complete interval procedure and a true CV+ comparison;
# (c) sensitivity of the data audit to its thresholds, and a scaling-relation check of the OH energies; (d) nested hyperparameter tuning;
# (e) a third model and empirical-residual probabilities for the candidate screening. Set `QUICK = True` for a fast test run with fewer repeats.

# %%
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.linear_model import HuberRegressor
QUICK = False
ETm = lambda n=200, seed=0: ExtraTreesRegressor(n, n_jobs=-1, random_state=seed)
OUT = CONFIG["out_dir"]
def q90(res, a=0.10):
    k = min(math.ceil((len(res) + 1) * (1 - a)), len(res)); return float(np.sort(res)[k - 1])

# material vectors (composition features) for distance to the training set
_ALLM = sorted(set().union(*[set(TAB[f][1].material) for f in TAB]))
_MATF = pd.DataFrame({m: comp_feats(m) for m in _ALLM}).T; _MU, _SD = _MATF.mean(), _MATF.std().replace(0, 1)
_V = {}
def _vec(m):
    if m not in _V: _V[m] = ((pd.Series(comp_feats(m))[_MATF.columns] - _MU) / _SD).values.astype(float)
    return _V[m]
def nn_dist(ms, ref, exclude_self=True):
    refl = sorted(ref); R = np.array([_vec(m) for m in refl]); out = []
    for m in ms:
        d = np.linalg.norm(R - _vec(m), axis=1)
        if exclude_self and m in ref: d = d[[r != m for r in refl]]
        out.append(d.min() if len(d) else np.inf)
    return np.array(out)

# ---- (a) entries per material
rows = []
for fam, (X, M) in TAB.items():
    Xf = X.fillna(0); y = M.y.values; g = M.material.values; key = (M.material + "|" + M.ads).values
    for k in [1, 2, 4, 8, 100]:
        rr = []
        for rep in range(1 if QUICK else 3):
            rg = np.random.default_rng(rep); keep = []
            for kk in pd.unique(key):
                idx = np.where(key == kk)[0]; keep += list(rg.choice(idx, min(k, len(idx)), replace=False))
            keep = np.array(sorted(keep)); Xs, ys, gs = Xf.iloc[keep], y[keep], g[keep]; pr = np.zeros(len(ys)); pg = np.zeros(len(ys))
            for tr, te in KFold(5, shuffle=True, random_state=rep).split(Xs):
                m = ETm(150); m.fit(Xs.iloc[tr], ys[tr]); pr[te] = m.predict(Xs.iloc[te])
            ug = np.array(sorted(set(gs))); perm = np.random.default_rng(rep).permutation(len(ug)); fo = {m_: perm[i] % 5 for i, m_ in enumerate(ug)}; f = np.array([fo[m_] for m_ in gs])
            for kf in range(5):
                tr, te = np.where(f != kf)[0], np.where(f == kf)[0]; m = ETm(150); m.fit(Xs.iloc[tr], ys[tr]); pg[te] = m.predict(Xs.iloc[te])
            rr.append((len(keep) / len(set(gs)), np.abs(ys - pr).mean(), np.abs(ys - pg).mean()))
        a = np.array(rr); rows.append(dict(family=fam, k_per_material_adsorbate=k, entries_per_material=a[:, 0].mean(), MAE_random=a[:, 1].mean(), MAE_grouped=a[:, 2].mean(), ratio=(a[:, 2] / a[:, 1]).mean()))
RED = pd.DataFrame(rows); RED.round(3).to_csv(f"{OUT}/redundancy.csv", index=False); print(RED.round(3).to_string(index=False))

# %%
# ---- (b) conditional coverage of the complete procedure (outer splits of materials) and true CV+
def cond_cov(fam, n_outer=12, alpha=0.10):
    X, M = TAB[fam]; Xf = X.fillna(0); y = M.y.values; g = M.material.values; ALL = np.array(sorted(set(g))); recs = []
    for rep in range(3 if QUICK else n_outer):
        rs = np.random.default_rng(rep); perm = rs.permutation(len(ALL)); nte = int(round(0.2 * len(ALL)))
        te_m = set(ALL[perm[:nte]]); pool_m = set(ALL[perm[nte:]])
        pool = np.where([m in pool_m for m in g])[0]; test = np.where([m in te_m for m in g])[0]; gp = g[pool]
        ugp = np.array(sorted(pool_m)); pp = np.random.default_rng(100 + rep).permutation(len(ugp)); fo = {m: pp[i] % 5 for i, m in enumerate(ugp)}; fp = np.array([fo[m] for m in gp])
        oof = np.zeros(len(pool)); dist = np.zeros(len(pool)); fms = []
        for k in range(5):
            tr = pool[fp != k]; tei = np.where(fp == k)[0]; m = ETm(150, seed=k); m.fit(Xf.iloc[tr], y[tr]); oof[tei] = m.predict(Xf.iloc[pool[tei]]); fms.append(m)
            trm = set(g[tr]); dm = {mm: nn_dist([mm], trm, False)[0] for mm in set(gp[tei])}; dist[tei] = [dm[x] for x in gp[tei]]
        res = np.abs(y[pool] - oof); final = ETm(150, seed=99); final.fit(Xf.iloc[pool], y[pool]); pt = final.predict(Xf.iloc[test]); yt = y[test]
        dte = nn_dist(g[test], pool_m); near_ref = dte <= np.median(dist)
        def cover(h):
            ok = np.abs(yt - pt) <= h; return ok.mean(), ok[near_ref].mean(), ok[~near_ref].mean(), float(np.mean(h))
        out = {"single": cover(q90(res))}
        for qq in [0.33, 0.5, 0.67]:
            th = np.quantile(dist, qq); out[f"split{qq}"] = cover(np.where(dte <= th, q90(res[dist <= th]), q90(res[dist > th])))
        Pm = np.stack([fm.predict(Xf.iloc[test]) for fm in fms], axis=1); mu_i = Pm[:, fp]
        lo = np.quantile(mu_i - res[None, :], alpha, axis=1); hi = np.quantile(mu_i + res[None, :], 1 - alpha, axis=1); ok = (yt >= lo) & (yt <= hi)
        out["cvplus"] = (ok.mean(), ok[near_ref].mean(), ok[~near_ref].mean(), float(np.mean((hi - lo) / 2)))
        for k_, v in out.items(): recs.append(dict(family=fam, rep=rep, method=k_, cov=v[0], cov_near=v[1], cov_far=v[2], halfwidth=v[3]))
    return pd.DataFrame(recs)
CC = pd.concat([cond_cov(f) for f in TAB]); CC.to_csv(f"{OUT}/conditional_coverage_raw.csv", index=False)
CCS = CC.groupby(["family", "method"])[["cov", "cov_near", "cov_far", "halfwidth"]].agg(["mean", "std"]).round(3); CCS.to_csv(f"{OUT}/conditional_coverage.csv"); print(CCS.to_string())

# %%
# ---- (c) audit sensitivity, overlap with the main-model flags, scaling-relation check
rows, FL = [], {}
for fam, (X, M) in TAB.items():
    Xf = X.fillna(0); y = M.y.values; g = M.material.values; oof = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(Xf, y, g):
        m = ETm(200); m.fit(Xf.iloc[tr], y[tr]); oof[te] = m.predict(Xf.iloc[te])
    res = y - oof; mae = np.abs(res).mean(); D = M.copy(); D["oof"] = oof; D["res"] = res; FL[fam] = D
    for a in [0.5, 0.8, 1.0, 1.5]:
        for mult in [3, 4, 5]:
            thr = max(a, mult * mae); fl = np.abs(res) > thr
            rows.append(dict(family=fam, abs_thr=a, mult=mult, threshold_eV=round(thr, 2), n_flagged=int(fl.sum()), Q90_all=round(q90(np.abs(res)), 3), Q90_cleaned=round(q90(np.abs(res[~fl])), 3)))
AUD = pd.DataFrame(rows); AUD.to_csv(f"{OUT}/audit_sensitivity.csv", index=False); print(AUD.to_string(index=False))
for fam in TAB:
    D = FL[fam]; thr = max(0.8, 4 * np.abs(D.res).mean()); et = D[np.abs(D.res) > thr]; mk = lambda df: set(zip(df.material, df.ads, df.site.astype(str), df.strain.round(1), df.y.round(2)))
    mainfl = pd.read_csv(f"{OUT}/suspect_entries_{fam}.csv"); a_, b_ = mk(mainfl), mk(et)
    print(f"{fam}: main-model flags {len(a_)}, extra-trees flags {len(b_)}, in both {len(a_ & b_)} ({100 * len(a_ & b_) / max(len(a_), 1):.0f}% of main-model flags)")
z = FL["OX"][FL["OX"].strain == 0]; o = z[z.ads == "O"].groupby("material").y.min(); oh = z[z.ads == "OH"].groupby("material").y.min()
P = pd.concat([o.rename("O"), oh.rename("OH")], axis=1).dropna(); hub = HuberRegressor().fit(P[["O"]], P.OH); P["fit"] = hub.predict(P[["O"]]); P["dev"] = P.OH - P.fit
MAD = float(np.abs(P.dev - P.dev.median()).median()); P["dev_in_MAD"] = P.dev / MAD; P.round(3).to_csv(f"{OUT}/scaling_OH_vs_O.csv")
print(f"OH = {hub.coef_[0]:.2f} O + {hub.intercept_:.2f} eV (n={len(P)}); MAD of deviations {MAD:.2f} eV"); print(P.reindex(["Ni3Fe", "Zn3Mn", "Fe", "Co3Ti", "Ni3Mn", "Pt"]).round(2).to_string())

# %%
# ---- (d) nested hyperparameter tuning (extra trees): does tuning change the gap?
grid = dict(max_features=[0.3, 0.5, 0.8, 1.0], min_samples_leaf=[1, 2, 4], max_depth=[None, 10]); rows = []
for fam, (X, M) in TAB.items():
    Xf = X.fillna(0); y = M.y.values; g = M.material.values; r = {}
    for scheme in ["random", "grouped"]:
        pu = np.zeros(len(y)); pt_ = np.zeros(len(y))
        outer = KFold(5, shuffle=True, random_state=0).split(Xf) if scheme == "random" else GroupKFold(5).split(Xf, y, g)
        for tr, te in outer:
            m = ETm(150); m.fit(Xf.iloc[tr], y[tr]); pu[te] = m.predict(Xf.iloc[te])
            inner = KFold(3, shuffle=True, random_state=1) if scheme == "random" else GroupKFold(3)
            cv = list(inner.split(Xf.iloc[tr], y[tr], g[tr] if scheme == "grouped" else None))
            rs_ = RandomizedSearchCV(ExtraTreesRegressor(150, n_jobs=-1, random_state=0), grid, n_iter=3 if QUICK else 8, cv=cv, scoring="neg_mean_absolute_error", random_state=0)
            rs_.fit(Xf.iloc[tr], y[tr]); pt_[te] = rs_.best_estimator_.predict(Xf.iloc[te])
        r[scheme] = (np.abs(y - pu).mean(), np.abs(y - pt_).mean())
    rows.append(dict(family=fam, MAE_random_untuned=r["random"][0], MAE_random_tuned=r["random"][1], MAE_grouped_untuned=r["grouped"][0], MAE_grouped_tuned=r["grouped"][1],
                     ratio_untuned=r["grouped"][0] / r["random"][0], ratio_tuned=r["grouped"][1] / r["random"][1]))
TUN = pd.DataFrame(rows); TUN.round(3).to_csv(f"{OUT}/tuning.csv", index=False); print(TUN.round(3).to_string(index=False))

# %%
# ---- (e) third model for the candidate screening, empirical-residual probabilities, three-model consensus
fk = {}
for fam in TAB:
    x_ = pd.read_csv(f"{OUT}/suspect_entries_{fam}.csv"); fk[fam] = set(zip(x_.material, x_.ads, x_.site.astype(str), x_.strain.round(1), x_.y.round(2)))
X, M = TAB["H"]; Xf = X.fillna(0); y = M.y.values; g = M.material.values
Xc, Mc0 = build_table(read_split_json(paths["scr_H"]), default_ads="H"); Xc = Xc.reindex(columns=X.columns, fill_value=0).fillna(0)
for m_ in set(Mc0.material): _vec(m_) if m_ in _ALLM else _V.setdefault(m_, ((pd.Series(comp_feats(m_))[_MATF.columns] - _MU) / _SD).values.astype(float))
EH = PT["H"]["H"]; W = CONFIG["window_H"]; ET_BEST = {}
for variant in ["cleaned", "all"]:
    keys = list(zip(M.material, M.ads, M.site.astype(str), M.strain.round(1), M.y.round(2))); keep = np.array([(variant == "all") or (k not in fk["H"]) for k in keys])
    Xk, yk, gk = Xf[keep].reset_index(drop=True), y[keep], g[keep]; oof = np.zeros(len(yk)); dist = np.zeros(len(yk))
    for tr, te in GroupKFold(5).split(Xk, yk, gk):
        m = ETm(200); m.fit(Xk.iloc[tr], yk[tr]); oof[te] = m.predict(Xk.iloc[te]); trm = set(gk[tr]); dm = {mm: nn_dist([mm], trm, False)[0] for mm in set(gk[te])}; dist[te] = [dm[x] for x in gk[te]]
    sres = yk - oof; thr = np.median(dist); near = dist <= thr; Qn, Qf = q90(np.abs(sres[near])), q90(np.abs(sres[~near])); final = ETm(300); final.fit(Xk, yk)
    Mc = Mc0.copy(); Mc["pred"] = final.predict(Xc); trm = set(gk); d_ = np.array([0.0 if m in trm else nn_dist([m], trm, False)[0] for m in Mc.material])
    Mc["Q"] = np.where(d_ <= thr, Qn, Qf); Mc["dE"] = Mc.pred - EH; Mc["near"] = d_ <= thr
    best = Mc.loc[Mc.groupby(["material", "strain"]).dE.apply(lambda s: s.abs().idxmin())].copy()
    lo, hi = np.maximum(best.pred - best.Q, EH - W), np.minimum(best.pred + best.Q, EH + W); best["P_uniform"] = np.clip(hi - lo, 0, None) / (2 * best.Q)
    best["P_empirical"] = [np.mean(np.abs(p + (sres[near] if nr else sres[~near]) - EH) <= W) for p, nr in zip(best.pred, best.near)]
    best["precious"] = best.material.apply(lambda m: min(ELEM[e][5] for e in parse_formula(m)) < -1); best["et_in_window"] = best.dE.abs() <= W; ET_BEST[variant] = best
    print(f"{variant}: half-widths near/far {Qn:.2f}/{Qf:.2f} eV; maximum P(uniform) {best.P_uniform.max():.2f}, maximum P(empirical) {best.P_empirical.max():.2f}; median P(empirical) of in-window rows {best[best.et_in_window].P_empirical.median():.2f}")
    best.round(3).to_csv(f"{OUT}/screening_extratrees_{variant}.csv", index=False)
# any-site, same-strain consensus of three models (main model table, extra trees, original random forest)
xb = pd.read_csv(f"{OUT}/candidates_HER.csv"); xg = xb.assign(ok=xb.dE_vs_Pt.abs() <= W).set_index(["material", "strain"]).ok
Sr = read_split_json(paths["scr_H"]); Sr["dE"] = Sr["Eads_RF"] - EH; rf = Sr.groupby(["Material", "Strain"]).dE.apply(lambda a: a.abs().min()).le(W); rf.index.names = ["material", "strain"]
for variant, best in ET_BEST.items():
    et = best.set_index(["material", "strain"]).et_in_window; T = pd.concat([xg.rename("main_model"), et.rename("extra_trees"), rf.rename("original_RF")], axis=1).dropna()
    T["precious"] = [min(ELEM[e][5] for e in parse_formula(m)) < -1 for m in T.index.get_level_values(0)]; T.to_csv(f"{OUT}/consensus_three_models_{variant}.csv")
    np_ = T[~T.precious]; allc = np_[np_.main_model & np_.extra_trees & np_.original_RF].reset_index()
    print(variant, "materials without precious metals in the window for all three models:", {m: list(s.strain) for m, s in allc.groupby("material")})

# %% [markdown]
# ## 11. Download your results

# %%
import shutil
for f in FILES.values():
    p = os.path.join(CONFIG["data_dir"], f)
    if os.path.exists(p): shutil.copy(p, CONFIG["out_dir"])
shutil.make_archive("caliber_outputs", "zip", CONFIG["out_dir"])
try:
    from google.colab import files
    files.download("caliber_outputs.zip")
except ImportError:
    print("Not in Colab. Results zip saved as caliber_outputs.zip")
