"""Generate continuous gap-filled daily GTMBA downwelling LWR and SWR datasets (2000-2023)
using the best-performing global ML models from the unified leak-free benchmark:

  - LWR (+CAF): EML (3-fold OOF non-negative Ridge blend of KNN, RFR, ExtraTrees, HistGBR, XGBoost, LightGBM)
      Out-of-time Jan 2022-Jun 2023 benchmark: RMSE = 8.540 W m-2, R2 = 0.760, Bias = -0.061 W m-2
  - SWR (+CAF): HistGBR (HistGradientBoostingRegressor)
      Out-of-time Jan 2022-Jun 2023 benchmark: RMSE = 23.219 W m-2, R2 = 0.833, Bias = -3.181 W m-2

Quality Flag (*_FLAG):
  0 = Original GTMBA in situ observation retained
  1 = Missing observation gap-filled with ML prediction from collocated CERES predictors
  2 = Missing CERES predictor(s) (cannot impute)
"""

import os
import time
import warnings
import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA_IN = os.path.join(ROOT, "Data", "Original")
OUT_GLO = os.path.join(HERE, "data", "global")
OUT_REG = os.path.join(HERE, "data", "regional")
OUT_META = os.path.join(HERE, "metadata")
for d in (OUT_GLO, OUT_REG, OUT_META):
    os.makedirs(d, exist_ok=True)

FEATS_CAF = ["YEAR", "MON", "LAT", "LON", "CAFC", "CAFM", "CAFD", "RADC", "RADM", "RADD"]


def assign_basin(lon):
    lon = float(lon) % 360.0
    if 40.0 <= lon <= 115.0:
        return "RAMA"
    if 120.0 <= lon <= 270.0:
        return "TRITON"
    return "PIRATA"


def load_all_csv(path, band):
    raw_cols = ["YEAR", "MON", "DAY", "LAT", "LON", "CAFC", "CAFM", "CAFD", "RADC", "RADM", "RADD", "OBS"]
    df = pd.read_csv(path, low_memory=False)
    df.columns = raw_cols
    for c in raw_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["YEAR", "MON", "DAY", "LAT", "LON"]).reset_index(drop=True)
    df["YEAR"] = df["YEAR"].astype(int)
    df["MON"] = df["MON"].astype(int)
    df["DAY"] = df["DAY"].astype(int)
    df["DATE"] = pd.to_datetime(dict(year=df["YEAR"], month=df["MON"], day=df["DAY"]), errors="coerce").dt.strftime("%Y-%m-%d")
    df["BASIN"] = df["LON"].map(assign_basin)
    df = df.sort_values(["BASIN", "LAT", "LON", "YEAR", "MON", "DAY"]).reset_index(drop=True)
    return df


def fit_predict_eml(X_tr, y_tr, X_all):
    """Best LWR model: 3-fold OOF non-negative Ridge blend of 6 diverse learners."""
    kf = KFold(n_splits=3, shuffle=True, random_state=42)
    oof = np.zeros((len(X_tr), 6))
    for fold, (ti, vi) in enumerate(kf.split(X_tr)):
        oof[vi, 0] = Pipeline([("sc", RobustScaler()), ("m", KNeighborsRegressor(n_neighbors=25, weights="distance", n_jobs=-1))]).fit(X_tr[ti], y_tr[ti]).predict(X_tr[vi])
        oof[vi, 1] = RandomForestRegressor(n_estimators=50, max_depth=16, min_samples_leaf=4, random_state=42 + fold, n_jobs=-1).fit(X_tr[ti], y_tr[ti]).predict(X_tr[vi])
        oof[vi, 2] = ExtraTreesRegressor(n_estimators=50, max_depth=18, min_samples_leaf=4, random_state=42 + fold, n_jobs=-1).fit(X_tr[ti], y_tr[ti]).predict(X_tr[vi])
        oof[vi, 3] = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=7, random_state=42 + fold).fit(X_tr[ti], y_tr[ti]).predict(X_tr[vi])
        oof[vi, 4] = xgb.XGBRegressor(n_estimators=220, learning_rate=0.05, max_depth=6, subsample=0.8, random_state=42 + fold, n_jobs=-1, verbosity=0).fit(X_tr[ti], y_tr[ti]).predict(X_tr[vi])
        oof[vi, 5] = lgb.LGBMRegressor(n_estimators=220, learning_rate=0.05, max_depth=7, num_leaves=63, subsample=0.8, random_state=42 + fold, n_jobs=-1, verbose=-1).fit(X_tr[ti], y_tr[ti]).predict(X_tr[vi])

    meta = Ridge(alpha=10.0, positive=True).fit(oof, y_tr)
    weights = dict(zip(["KNN", "RFR", "ExtraTrees", "HistGBR", "XGBoost", "LightGBM"], np.round(meta.coef_, 4).tolist()))
    print("  EML OOF weights:", weights)

    # Fit full base models on all valid observed 2000-2023 records
    p_all = np.zeros((len(X_all), 6))
    p_all[:, 0] = Pipeline([("sc", RobustScaler()), ("m", KNeighborsRegressor(n_neighbors=25, weights="distance", n_jobs=-1))]).fit(X_tr, y_tr).predict(X_all)
    p_all[:, 1] = RandomForestRegressor(n_estimators=100, max_depth=18, min_samples_leaf=4, random_state=42, n_jobs=-1).fit(X_tr, y_tr).predict(X_all)
    p_all[:, 2] = ExtraTreesRegressor(n_estimators=100, max_depth=20, min_samples_leaf=4, random_state=42, n_jobs=-1).fit(X_tr, y_tr).predict(X_all)
    p_all[:, 3] = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05, max_depth=8, min_samples_leaf=20, random_state=42).fit(X_tr, y_tr).predict(X_all)
    p_all[:, 4] = xgb.XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbosity=0).fit(X_tr, y_tr).predict(X_all)
    p_all[:, 5] = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, max_depth=7, num_leaves=63, subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1).fit(X_tr, y_tr).predict(X_all)
    return meta.predict(p_all)


def fit_predict_histgbr(X_tr, y_tr, X_all):
    """Best SWR model: HistGradientBoostingRegressor."""
    m = HistGradientBoostingRegressor(
        max_iter=250, learning_rate=0.05, max_depth=8, min_samples_leaf=20, random_state=42
    ).fit(X_tr, y_tr)
    return m.predict(X_all)


def main():
    t0 = time.time()
    summary_rows = []

    for band, fname, model_name, fn, pref in [
        ("LWR", "lw_all.csv", "EML (+CAF)", fit_predict_eml, "LW"),
        ("SWR", "sw_all.csv", "HistGBR (+CAF)", fit_predict_histgbr, "SW"),
    ]:
        print(f"\n=== Generating gap-filled {band} dataset using {model_name} ===")
        df = load_all_csv(os.path.join(DATA_IN, fname), band)

        pred_ok = df[FEATS_CAF].notna().all(axis=1)
        obs_ok = df["OBS"].notna()
        tr_mask = pred_ok & obs_ok

        X_tr = df.loc[tr_mask, FEATS_CAF].values
        y_tr = df.loc[tr_mask, "OBS"].values
        X_pred = df.loc[pred_ok, FEATS_CAF].values

        print(f"  Total rows: {len(df):,} | Observed (train): {tr_mask.sum():,} | Valid CERES predictors: {pred_ok.sum():,} | Missing OBS to fill: {(pred_ok & ~obs_ok).sum():,}")
        preds = fn(X_tr, y_tr, X_pred)
        if band == "SWR":
            preds = np.clip(preds, 0.0, None)

        df[f"{pref}_PRED_ML"] = np.nan
        df.loc[pred_ok, f"{pref}_PRED_ML"] = np.round(preds, 2)

        # Build final gap-filled column & quality flag
        df[f"{pref}_GAPFILLED"] = df["OBS"]
        fill_mask = (~obs_ok) & pred_ok
        df.loc[fill_mask, f"{pref}_GAPFILLED"] = df.loc[fill_mask, f"{pref}_PRED_ML"]

        df[f"{pref}_FLAG"] = 2  # missing CERES predictor
        df.loc[fill_mask, f"{pref}_FLAG"] = 1  # ML gap-filled
        df.loc[obs_ok, f"{pref}_FLAG"] = 0  # original observation

        # Clean publication column names
        out_df = df.rename(columns={
            "RADC": f"{pref}C",
            "RADM": f"{pref}M",
            "RADD": f"{pref}D",
            "OBS": f"{pref}O",
        })[[
            "DATE", "YEAR", "MON", "DAY", "BASIN", "LAT", "LON",
            "CAFC", "CAFM", "CAFD", f"{pref}C", f"{pref}M", f"{pref}D",
            f"{pref}O", f"{pref}_PRED_ML", f"{pref}_GAPFILLED", f"{pref}_FLAG",
        ]]

        glo_path = os.path.join(OUT_GLO, f"GTMBA_{band}_gapfilled_global_2000_2023.csv")
        out_df.to_csv(glo_path, index=False)
        print(f"  Saved {glo_path} ({len(out_df):,} rows)")

        for scope, sub in [("Global", out_df)] + [(b, out_df[out_df["BASIN"] == b]) for b in ["PIRATA", "RAMA", "TRITON"]]:
            if scope != "Global":
                reg_path = os.path.join(OUT_REG, f"GTMBA_{band}_gapfilled_{scope}_2000_2023.csv")
                sub.to_csv(reg_path, index=False)
            n_tot = len(sub)
            n_obs = int((sub[f"{pref}_FLAG"] == 0).sum())
            n_fil = int((sub[f"{pref}_FLAG"] == 1).sum())
            n_un = int((sub[f"{pref}_FLAG"] == 2).sum())
            summary_rows.append({
                "Band": band, "Basin": scope, "Best_Model": model_name,
                "Date_Min": str(sub["DATE"].min()), "Date_Max": str(sub["DATE"].max()),
                "Total_Rows": n_tot,
                "Original_Observed_Flag0": n_obs,
                "ML_Gapfilled_Flag1": n_fil,
                "Unfillable_NoCERES_Flag2": n_un,
                "Completeness_Before_Pct": round(100.0 * n_obs / n_tot, 2),
                "Completeness_After_Pct": round(100.0 * (n_obs + n_fil) / n_tot, 2),
            })

    sum_path = os.path.join(OUT_META, "gapfilling_summary.csv")
    sdf = pd.DataFrame(summary_rows)
    sdf.to_csv(sum_path, index=False)
    print("\n=== GAP-FILLING SUMMARY ===")
    print(sdf.to_string(index=False))
    print(f"\nCOMPLETED in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
