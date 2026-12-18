"""Train the upgraded Dual-Mode Diamond AI valuation & quantile uncertainty suite.

Run:  python train.py
Creates: model_parts/model.part*, metrics.json, errors.csv, baseline.json
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

from model_io import save_model
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from ml_core import (
    CUT_ORDER,
    COLOR_ORDER,
    CLARITY_ORDER,
    FEATURES_4C,
    FEATURES_FULL,
    DiamondValuationSuite,
    build_features,
    clean_training_dataframe,
)

HERE = Path(__file__).resolve().parent

SEED = 42
random.seed(SEED)
np.random.seed(SEED)


def make_hgb() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=450,
        learning_rate=0.05,
        max_leaf_nodes=63,
        min_samples_leaf=15,
        l2_regularization=0.1,
        random_state=SEED,
    )


def make_et() -> ExtraTreesRegressor:
    return ExtraTreesRegressor(
        n_estimators=75,
        max_depth=19,
        min_samples_leaf=4,
        n_jobs=-1,
        random_state=SEED,
    )


def make_quantile(q: float) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        loss="quantile",
        quantile=q,
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=45,
        min_samples_leaf=20,
        random_state=SEED,
    )


def calibrate_conformal_scale(
    y_true: np.ndarray,
    point_pred: np.ndarray,
    q10_pred: np.ndarray,
    q90_pred: np.ndarray,
    target_coverage: float = 0.80,
) -> float:
    """Find multiplier on quantile half-widths so held-out coverage matches target."""
    lo_gap = np.maximum(point_pred - q10_pred, point_pred * 0.04)
    hi_gap = np.maximum(q90_pred - point_pred, point_pred * 0.04)
    best_scale = 1.0
    best_diff = 999.0
    for scale in np.linspace(0.70, 1.50, 81):
        lo = np.minimum(point_pred * 0.96, point_pred - lo_gap * scale)
        hi = np.maximum(point_pred * 1.04, point_pred + hi_gap * scale)
        cov = float(np.mean((y_true >= lo) & (y_true <= hi)))
        diff = abs(cov - target_coverage)
        if diff < best_diff:
            best_diff = diff
            best_scale = float(scale)
    return round(best_scale, 3)


def evaluate_cv(df_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """Run honest 5-fold cross-validation across baseline, linear, RF, HGB, and Ensemble."""
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    X_full = build_features(df_train, include_geometry=True)
    X_4c = build_features(df_train, include_geometry=False)
    y_arr = y_train.values
    y_log = np.log(y_arr)

    scores: dict[str, list[float]] = {
        "Baseline (Mean)": [],
        "Ridge Regression (Log-Space)": [],
        "RandomForest (Full Geometry)": [],
        "HistGradientBoosting (Full Geometry)": [],
        "Ensemble 4C Core (HGB + ExtraTrees)": [],
        "Ensemble Full Geometry (HGB + ExtraTrees)": [],
    }

    for tr_idx, va_idx in kf.split(X_full):
        Xtr_f, Xva_f = X_full.iloc[tr_idx], X_full.iloc[va_idx]
        Xtr_4, Xva_4 = X_4c.iloc[tr_idx], X_4c.iloc[va_idx]
        ytr_l, yva = y_log[tr_idx], y_arr[va_idx]

        # 1. Baseline
        dum = DummyRegressor(strategy="mean").fit(Xtr_f, y_arr[tr_idx])
        scores["Baseline (Mean)"].append(mean_absolute_error(yva, dum.predict(Xva_f)))

        # 2. Ridge
        ridge = Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=1.0))]).fit(Xtr_f, ytr_l)
        scores["Ridge Regression (Log-Space)"].append(mean_absolute_error(yva, np.exp(ridge.predict(Xva_f))))

        # 3. Random Forest
        rf = RandomForestRegressor(
            n_estimators=50, max_depth=16, min_samples_leaf=8, n_jobs=-1, random_state=SEED
        ).fit(Xtr_f, ytr_l)
        scores["RandomForest (Full Geometry)"].append(mean_absolute_error(yva, np.exp(rf.predict(Xva_f))))

        # 4. HistGradientBoosting
        hgb_f = make_hgb().fit(Xtr_f, ytr_l)
        pred_hgb = np.exp(hgb_f.predict(Xva_f))
        scores["HistGradientBoosting (Full Geometry)"].append(mean_absolute_error(yva, pred_hgb))

        # 5. ExtraTrees + Blend (Full Geometry)
        et_f = make_et().fit(Xtr_f, ytr_l)
        pred_blend_f = np.exp(0.58 * hgb_f.predict(Xva_f) + 0.42 * et_f.predict(Xva_f))
        scores["Ensemble Full Geometry (HGB + ExtraTrees)"].append(mean_absolute_error(yva, pred_blend_f))

        # 6. 4C Core Ensemble
        hgb_4 = make_hgb().fit(Xtr_4, ytr_l)
        et_4 = make_et().fit(Xtr_4, ytr_l)
        pred_blend_4 = np.exp(0.58 * hgb_4.predict(Xva_4) + 0.42 * et_4.predict(Xva_4))
        scores["Ensemble 4C Core (HGB + ExtraTrees)"].append(mean_absolute_error(yva, pred_blend_4))

    cv_summary = {}
    for name, vals in scores.items():
        arr = np.array(vals)
        cv_summary[name] = {
            "mean_error_usd": round(float(arr.mean()), 1),
            "std": round(float(arr.std()), 1),
        }
        print(f"{name:44s} CV MAE = ${arr.mean():8.1f} +/- {arr.std():.1f}")
    return cv_summary


def main() -> None:
    t0 = time.time()
    raw = pd.read_csv(HERE / "diamonds.csv")
    df, dropped = clean_training_dataframe(raw)
    print(f"Loaded {len(raw):,} rows -> cleaned {len(df):,} rows (dropped {dropped} duplicate/invalid rows)")

    df_train, df_test = train_test_split(df, test_size=0.2, random_state=SEED)
    df_train = df_train.reset_index(drop=True)
    df_test = df_test.reset_index(drop=True)
    y_train = df_train["price"]
    y_test = df_test["price"]

    print("Running 5-fold cross-validation benchmark...")
    cv_summary = evaluate_cv(df_train, y_train)

    # Split training into core fit + conformal calibration fold (no test leakage)
    df_fit, df_cal = train_test_split(df_train, test_size=0.15, random_state=SEED)
    X_fit_4 = build_features(df_fit, include_geometry=False)
    X_cal_4 = build_features(df_cal, include_geometry=False)
    X_fit_f = build_features(df_fit, include_geometry=True)
    X_cal_f = build_features(df_cal, include_geometry=True)
    y_fit_log = np.log(df_fit["price"].values)
    y_cal_arr = df_cal["price"].values

    print("Calibrating quantile intervals on held-out calibration split...")
    cal_hgb_4 = make_hgb().fit(X_fit_4, y_fit_log)
    cal_et_4 = make_et().fit(X_fit_4, y_fit_log)
    cal_q10_4 = make_quantile(0.10).fit(X_fit_4, y_fit_log)
    cal_q90_4 = make_quantile(0.90).fit(X_fit_4, y_fit_log)
    conf_4c = calibrate_conformal_scale(
        y_cal_arr,
        np.exp(0.58 * cal_hgb_4.predict(X_cal_4) + 0.42 * cal_et_4.predict(X_cal_4)),
        np.exp(cal_q10_4.predict(X_cal_4)),
        np.exp(cal_q90_4.predict(X_cal_4)),
    )

    cal_hgb_f = make_hgb().fit(X_fit_f, y_fit_log)
    cal_et_f = make_et().fit(X_fit_f, y_fit_log)
    cal_q10_f = make_quantile(0.10).fit(X_fit_f, y_fit_log)
    cal_q90_f = make_quantile(0.90).fit(X_fit_f, y_fit_log)
    conf_full = calibrate_conformal_scale(
        y_cal_arr,
        np.exp(0.58 * cal_hgb_f.predict(X_cal_f) + 0.42 * cal_et_f.predict(X_cal_f)),
        np.exp(cal_q10_f.predict(X_cal_f)),
        np.exp(cal_q90_f.predict(X_cal_f)),
    )

    # Fit final production models on 100% of df_train
    print("Fitting final production dual-mode models on full training set...")
    X_tr_4 = build_features(df_train, include_geometry=False)
    X_tr_f = build_features(df_train, include_geometry=True)
    y_tr_log = np.log(y_train.values)

    m4_hgb = make_hgb().fit(X_tr_4, y_tr_log)
    m4_et = make_et().fit(X_tr_4, y_tr_log)
    q10_4c = make_quantile(0.10).fit(X_tr_4, y_tr_log)
    q90_4c = make_quantile(0.90).fit(X_tr_4, y_tr_log)

    mf_hgb = make_hgb().fit(X_tr_f, y_tr_log)
    mf_et = make_et().fit(X_tr_f, y_tr_log)
    q10_full = make_quantile(0.10).fit(X_tr_f, y_tr_log)
    q90_full = make_quantile(0.90).fit(X_tr_f, y_tr_log)

    geom_stats = (
        df_train.groupby("cut")[["depth", "table"]]
        .median()
        .round(2)
        .to_dict(orient="index")
    )

    suite = DiamondValuationSuite(
        model_4c_hgb=m4_hgb,
        model_4c_et=m4_et,
        q10_4c=q10_4c,
        q90_4c=q90_4c,
        conformal_4c=conf_4c,
        model_full_hgb=mf_hgb,
        model_full_et=mf_et,
        q10_full=q10_full,
        q90_full=q90_full,
        conformal_full=conf_full,
        geom_stats=geom_stats,
    )

    # Touch untouched test set ONCE
    test_full_res = suite.predict_detailed(df_test)
    pred_full = np.array([r["estimate"] for r in test_full_res])
    lo_full = np.array([r["range_low"] for r in test_full_res])
    hi_full = np.array([r["range_high"] for r in test_full_res])

    test_4c_res = suite.predict_detailed(df_test[["carat", "cut", "color", "clarity"]])
    pred_4c = np.array([r["estimate"] for r in test_4c_res])
    lo_4c = np.array([r["range_low"] for r in test_4c_res])
    hi_4c = np.array([r["range_high"] for r in test_4c_res])

    y_te_arr = y_test.values
    pct_err_full = np.abs(pred_full - y_te_arr) / y_te_arr
    pct_err_4c = np.abs(pred_4c - y_te_arr) / y_te_arr
    signed_pct_err = (pred_full - y_te_arr) / y_te_arr * 100.0

    cov_full = float(np.mean((y_te_arr >= lo_full) & (y_te_arr <= hi_full)))
    cov_4c = float(np.mean((y_te_arr >= lo_4c) & (y_te_arr <= hi_4c)))

    per_group = {}
    for cut in CUT_ORDER:
        m = (df_test["cut"] == cut).values
        per_group[cut] = {
            "n": int(m.sum()),
            "mean_error_usd": round(float(mean_absolute_error(y_te_arr[m], pred_full[m])), 1),
            "median_error_pct": round(float(np.median(pct_err_full[m]) * 100), 2),
        }

    tier_defs = [
        ("< 0.50 ct", df_test["carat"] < 0.50),
        ("0.50 - 0.99 ct", (df_test["carat"] >= 0.50) & (df_test["carat"] < 1.00)),
        ("1.00 - 1.99 ct", (df_test["carat"] >= 1.00) & (df_test["carat"] < 2.00)),
        ("2.00+ ct", df_test["carat"] >= 2.00),
    ]
    per_carat_tier = {}
    for label, mask in tier_defs:
        m = mask.values
        per_carat_tier[label] = {
            "n": int(m.sum()),
            "mean_error_usd": round(float(mean_absolute_error(y_te_arr[m], pred_full[m])), 1),
            "median_error_pct": round(float(np.median(pct_err_full[m]) * 100), 2),
        }

    # Residual histogram (-30% to +30% in 12 buckets)
    clipped = np.clip(signed_pct_err, -30, 30)
    hist_counts, hist_edges = np.histogram(clipped, bins=12, range=(-30, 30))
    residual_histogram = [
        {"bin": f"{int(hist_edges[i])}% to {int(hist_edges[i+1])}%", "count": int(hist_counts[i])}
        for i in range(len(hist_counts))
    ]

    # Top feature importances from ExtraTrees Full Geometry model
    feat_imps = sorted(
        [
            {"feature": col, "importance": round(float(imp), 4)}
            for col, imp in zip(FEATURES_FULL, mf_et.feature_importances_)
        ],
        key=lambda r: r["importance"],
        reverse=True,
    )

    # Save top 50 worst predictions for error analysis
    errs = df_test[["carat", "cut", "color", "clarity", "depth", "table", "x", "y", "z"]].copy()
    errs["actual"] = y_te_arr
    errs["predicted"] = pred_full.round(0)
    errs["error_pct"] = (pct_err_full * 100).round(1)
    errs.sort_values("error_pct", ascending=False).head(50).to_csv(HERE / "errors.csv", index=False)

    # Compute average fallback ratio for backward compatibility info
    ratio_train = y_te_arr / pred_full
    low_r, high_r = np.quantile(ratio_train, [0.10, 0.90])

    metrics = {
        "best_model": "Ensemble Full Geometry (HGB + ExtraTrees)",
        "cv": cv_summary,
        "test_mean_error_usd": round(float(mean_absolute_error(y_te_arr, pred_full)), 1),
        "test_rmse_usd": round(float(root_mean_squared_error(y_te_arr, pred_full)), 1),
        "test_r2": round(float(r2_score(y_te_arr, pred_full)), 4),
        "median_error_pct": round(float(np.median(pct_err_full) * 100), 2),
        "mape_pct": round(float(np.mean(pct_err_full) * 100), 2),
        "test_4c_mean_error_usd": round(float(mean_absolute_error(y_te_arr, pred_4c)), 1),
        "test_4c_r2": round(float(r2_score(y_te_arr, pred_4c)), 4),
        "test_4c_median_error_pct": round(float(np.median(pct_err_4c) * 100), 2),
        "range_low_ratio": round(float(low_r), 3),
        "range_high_ratio": round(float(high_r), 3),
        "range_actually_covers": round(cov_full, 3),
        "range_4c_covers": round(cov_4c, 3),
        "conformal_scale_full": conf_full,
        "conformal_scale_4c": conf_4c,
        "rare_carat_above": round(float(df_train["carat"].quantile(0.99)), 2),
        "per_group": per_group,
        "per_carat_tier": per_carat_tier,
        "feature_importances": feat_imps[:12],
        "residual_histogram": residual_histogram,
        "geom_stats": geom_stats,
        "n_raw": len(raw),
        "n_dropped": dropped,
        "n_train": len(df_train),
        "n_test": len(df_test),
        "training_seconds": round(time.time() - t0, 1),
    }

    with open(HERE / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    save_model(suite, HERE)  # writes model_parts/model.partNNN (each < 25 MB for GitHub uploads)

    # Rich baseline distribution snapshot for statistical drift detection
    baseline = {
        "carat": json.loads(df_train["carat"].describe().to_json()),
        "price": json.loads(df_train["price"].describe().to_json()),
        "price_per_carat": json.loads((df_train["price"] / df_train["carat"]).describe().to_json()),
        "carat_sample_quantiles": [round(float(q), 3) for q in np.quantile(df_train["carat"].values, np.linspace(0, 1, 101))],
        "carat_hist_edges": [0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 5.5],
        "carat_hist_probs": (
            np.histogram(df_train["carat"].values, bins=[0.2, 0.4, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 5.5])[0]
            / len(df_train)
        ).round(5).tolist(),
        "cut_share": df_train["cut"].value_counts(normalize=True).reindex(CUT_ORDER).fillna(0).round(4).to_dict(),
        "color_share": df_train["color"].value_counts(normalize=True).reindex(COLOR_ORDER).fillna(0).round(4).to_dict(),
        "clarity_share": df_train["clarity"].value_counts(normalize=True).reindex(CLARITY_ORDER).fillna(0).round(4).to_dict(),
        "median_1ct_ideal_g_vs2": round(
            float(
                df_train[
                    (df_train["carat"].between(0.95, 1.05))
                    & (df_train["cut"] == "Ideal")
                    & (df_train["color"] == "G")
                    & (df_train["clarity"] == "VS2")
                ]["price"].median()
            ),
            1,
        ),
    }
    with open(HERE / "baseline.json", "w", encoding="utf-8") as f:
        json.dump(baseline, f, indent=2)

    print(f"Done in {metrics['training_seconds']}s! Test MAE=${metrics['test_mean_error_usd']}, "
          f"R2={metrics['test_r2']}, MedErr={metrics['median_error_pct']}%, Cov={cov_full:.3f}")


if __name__ == "__main__":
    main()
