"""Recent diamond market intelligence, drift detection, comparable sales, and CSV analysis."""
from __future__ import annotations

from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from build_market_data import market_calibration_factor
from ml_core import CUT_MAP, COLOR_MAP, CLARITY_MAP, CUT_ORDER

API_DIR = Path(__file__).parent
DATA_DIR = API_DIR / "data"


def load_monthly_market() -> pd.DataFrame:
    """Load the 2018-2026 monthly diamond market index series."""
    path = DATA_DIR / "market_index_monthly.csv"
    return pd.read_csv(path)


def load_recent_listings() -> pd.DataFrame:
    """Load recent 2025-2026 comparable diamond listings."""
    path = DATA_DIR / "recent_listings_2025_2026.csv"
    return pd.read_csv(path)


def compute_rsi(series: pd.Series, window: int = 14) -> float:
    """Compute a standard Relative Strength Index (0-100) on monthly index values."""
    delta = series.diff().dropna()
    if len(delta) < window:
        return 50.0
    recent = delta.iloc[-window:]
    gains = recent.clip(lower=0).mean()
    losses = (-recent.clip(upper=0)).mean()
    if losses == 0:
        return 100.0 if gains > 0 else 50.0
    rs = gains / losses
    return round(float(100.0 - (100.0 / (1.0 + rs))), 1)


def classify_regime(latest_val: float, peak_val: float, yoy_pct: float, mom_6m_vol: float) -> dict[str, str]:
    """Classify current market cycle phase from drawdown, momentum, and volatility."""
    drawdown = (latest_val - peak_val) / peak_val * 100.0
    if yoy_pct > 6.0:
        phase = "Expansion / Bull Run"
        signal = "Upward momentum; buyers face rising replacement costs."
    elif yoy_pct < -5.0:
        phase = "Macro Correction"
        signal = "Deflationary pressure; patience favors buyers over sellers."
    elif drawdown < -30.0 and abs(yoy_pct) <= 4.0 and mom_6m_vol < 6.0:
        phase = "Consolidation & Floor-Building"
        signal = "Volatility compressed near structural support; selective accumulation zone."
    else:
        phase = "Neutral Equilibrium"
        signal = "Range-bound trading with seasonal Q4/Q1 holiday firmness."
    return {"phase": phase, "signal": signal}


def compute_psi(expected_probs: list[float], actual_vals: np.ndarray, edges: list[float]) -> float:
    """Compute Population Stability Index (PSI) between training baseline and recent sample."""
    counts, _ = np.histogram(actual_vals, bins=edges)
    total = max(len(actual_vals), 1)
    actual_probs = np.maximum(counts / total, 1e-4)
    exp_probs = np.maximum(np.array(expected_probs, dtype=float), 1e-4)
    psi = float(np.sum((actual_probs - exp_probs) * np.log(actual_probs / exp_probs)))
    return round(psi, 4)


def compute_drift_diagnostics(df_recent: pd.DataFrame, baseline: dict[str, Any]) -> dict[str, Any]:
    """Measure statistical feature & price drift between recent observations and training baseline."""
    carats = df_recent["carat"].dropna().astype(float).values
    psi = compute_psi(baseline["carat_hist_probs"], carats, baseline["carat_hist_edges"])
    ks_stat, ks_p = ks_2samp(carats, np.array(baseline["carat_sample_quantiles"], dtype=float))

    base_mean_carat = float(baseline["carat"]["mean"])
    rec_mean_carat = float(np.mean(carats)) if len(carats) else base_mean_carat
    carat_shift_pct = (rec_mean_carat - base_mean_carat) / base_mean_carat * 100.0

    # Cut share comparison (Ideal share shift)
    base_ideal = float(baseline.get("cut_share", {}).get("Ideal", 0.40)) * 100.0
    rec_ideal = float((df_recent["cut"] == "Ideal").mean() * 100.0) if "cut" in df_recent and len(df_recent) else base_ideal

    severity = "Major Regime Shift" if psi >= 0.25 else "Moderate Drift" if psi >= 0.10 else "Stable"
    return {
        "psi_carat": psi,
        "drift_severity": severity,
        "ks_statistic": round(float(ks_stat), 4),
        "ks_p_value": round(float(ks_p), 6),
        "baseline_mean_carat": round(base_mean_carat, 2),
        "recent_mean_carat": round(rec_mean_carat, 2),
        "carat_shift_pct": round(float(carat_shift_pct), 1),
        "baseline_ideal_share_pct": round(base_ideal, 1),
        "recent_ideal_share_pct": round(rec_ideal, 1),
        "n_recent_rows": int(len(df_recent)),
    }


def get_market_calibration(
    carat: float,
    origin: str = "natural",
    cert: str = "GIA",
    base_estimate: float | None = None,
) -> dict[str, Any]:
    """Return 2026 market calibration factor and context from latest monthly benchmark."""
    monthly = load_monthly_market()
    latest = monthly.iloc[-1]
    idex_val = float(latest["natural_idex_index"])
    lgd_val = float(latest["lab_grown_1ct_usd"])
    factor = market_calibration_factor(carat, origin, idex_val, lgd_val, cert=cert, base_estimate=base_estimate)
    return {
        "calibration_factor": round(float(factor), 4),
        "latest_month": str(latest["date"]),
        "natural_idex_index": idex_val,
        "rough_zimnisky_index": float(latest["rough_zimnisky_index"]),
        "lab_grown_1ct_usd": lgd_val,
        "origin": origin,
        "cert": cert,
    }


def find_recent_comps(
    carat: float,
    cut: str,
    color: str,
    clarity: str,
    origin: str = "natural",
    limit: int = 6,
) -> list[dict[str, Any]]:
    """Find the most similar recent 2025-2026 market listings via weighted attribute distance."""
    listings = load_recent_listings()
    sub = listings[listings["origin"] == origin].copy()
    if sub.empty:
        sub = listings.copy()

    c_num = CUT_MAP.get(cut, 2)
    col_num = COLOR_MAP.get(color, 3)
    cla_num = CLARITY_MAP.get(clarity, 3)

    d_carat = np.abs(sub["carat"].values - carat) / max(carat, 0.3)
    d_cut = np.abs(sub["cut"].map(CUT_MAP).fillna(2).values - c_num) / 4.0
    d_col = np.abs(sub["color"].map(COLOR_MAP).fillna(3).values - col_num) / 6.0
    d_cla = np.abs(sub["clarity"].map(CLARITY_MAP).fillna(3).values - cla_num) / 7.0

    dist = 2.6 * d_carat + 0.7 * d_cut + 0.9 * d_col + 1.0 * d_cla
    sub["distance"] = dist
    sub["similarity_pct"] = np.round(np.clip(100.0 * np.exp(-dist * 0.9), 35.0, 99.5), 1)
    top = sub.sort_values(["distance", "date"], ascending=[True, False]).head(limit)

    comps = []
    for _, r in top.iterrows():
        comps.append({
            "date": str(r["date"]),
            "origin": str(r["origin"]),
            "cert": str(r["cert"]),
            "carat": float(r["carat"]),
            "cut": str(r["cut"]),
            "color": str(r["color"]),
            "clarity": str(r["clarity"]),
            "asking_price_usd": int(round(r["asking_price_usd"])),
            "fair_market_usd": int(round(r["fair_market_usd"])),
            "price_per_carat": round(float(r["price_per_carat"]), 0),
            "similarity_pct": float(r["similarity_pct"]),
        })
    return comps


def build_seasonal_matrix(monthly: pd.DataFrame) -> dict[str, Any]:
    """Compute monthly percentage returns across years and average seasonality per calendar month."""
    df = monthly[["date", "natural_idex_index"]].copy()
    df["mom_pct"] = df["natural_idex_index"].pct_change() * 100.0
    df["year"] = df["date"].str.slice(0, 4).astype(int)
    df["month"] = df["date"].str.slice(5, 7).astype(int)

    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    avg_by_month = []
    for m in range(1, 13):
        vals = df.loc[df["month"] == m, "mom_pct"].dropna()
        avg_by_month.append({
            "month": month_names[m - 1],
            "avg_mom_pct": round(float(vals.mean()), 2) if len(vals) else 0.0,
        })

    recent_years = sorted(df["year"].unique())[-5:]
    grid = []
    for yr in recent_years:
        sub = df[df["year"] == yr]
        row = {"year": int(yr), "months": []}
        for m in range(1, 13):
            cell = sub[sub["month"] == m]["mom_pct"]
            val = round(float(cell.iloc[0]), 2) if len(cell) and pd.notna(cell.iloc[0]) else None
            row["months"].append(val)
        grid.append(row)

    return {"month_names": month_names, "avg_by_month": avg_by_month, "heatmap": grid}


def analyze_market_overview(baseline: dict[str, Any]) -> dict[str, Any]:
    """Aggregate comprehensive recent market diagnostics, drift metrics, and series."""
    monthly = load_monthly_market()
    listings = load_recent_listings()

    idex = monthly["natural_idex_index"]
    latest = monthly.iloc[-1]
    prev_1m = monthly.iloc[-2]
    prev_3m = monthly.iloc[-4]
    prev_12m = monthly.iloc[-13]

    mom_pct = round(float((latest["natural_idex_index"] / prev_1m["natural_idex_index"] - 1.0) * 100.0), 2)
    qoq_pct = round(float((latest["natural_idex_index"] / prev_3m["natural_idex_index"] - 1.0) * 100.0), 2)
    yoy_pct = round(float((latest["natural_idex_index"] / prev_12m["natural_idex_index"] - 1.0) * 100.0), 2)

    peak_val = float(idex.max())
    peak_date = str(monthly.loc[idex.idxmax(), "date"])
    drawdown_pct = round(float((latest["natural_idex_index"] / peak_val - 1.0) * 100.0), 1)

    rets = idex.pct_change().dropna()
    vol_6m = round(float(rets.iloc[-6:].std() * np.sqrt(12) * 100.0), 2)
    rsi_14m = compute_rsi(idex, window=14)
    regime = classify_regime(float(latest["natural_idex_index"]), peak_val, yoy_pct, vol_6m)

    lgd_yoy = round(float((latest["lab_grown_1ct_usd"] / prev_12m["lab_grown_1ct_usd"] - 1.0) * 100.0), 2)

    drift = compute_drift_diagnostics(listings, baseline)

    # Recent listings segment summaries
    seg_summary = []
    for origin in ("natural", "lab_grown"):
        sub = listings[listings["origin"] == origin]
        seg_summary.append({
            "origin": origin,
            "count": int(len(sub)),
            "avg_carat": round(float(sub["carat"].mean()), 2),
            "median_price_usd": round(float(sub["asking_price_usd"].median())),
            "median_ppc_usd": round(float(sub["price_per_carat"].median())),
        })

    # Carat tier latest snapshot
    tier_changes = {
        "0.5 ct": round(float((latest["tier_05ct_index"] / monthly.loc[50, "tier_05ct_index"] - 1.0) * 100.0), 1),
        "1.0 ct": round(float((latest["tier_10ct_index"] / monthly.loc[50, "tier_10ct_index"] - 1.0) * 100.0), 1),
        "1.5 ct": round(float((latest["tier_15ct_index"] / monthly.loc[50, "tier_15ct_index"] - 1.0) * 100.0), 1),
        "2.0 ct": round(float((latest["tier_20ct_index"] / monthly.loc[50, "tier_20ct_index"] - 1.0) * 100.0), 1),
        "3.0+ ct": round(float((latest["tier_30ct_plus_index"] / monthly.loc[50, "tier_30ct_plus_index"] - 1.0) * 100.0), 1),
    }

    return {
        "snapshot": {
            "as_of": str(latest["date"]),
            "natural_idex_index": float(latest["natural_idex_index"]),
            "rough_zimnisky_index": float(latest["rough_zimnisky_index"]),
            "lab_grown_1ct_usd": float(latest["lab_grown_1ct_usd"]),
            "lgd_market_share_pct": float(latest["lgd_market_share_pct"]),
            "rough_supply_tightness": float(latest["rough_supply_tightness"]),
            "china_luxury_demand_idx": float(latest["china_luxury_demand_idx"]),
            "mom_pct": mom_pct,
            "qoq_pct": qoq_pct,
            "yoy_pct": yoy_pct,
            "lgd_yoy_pct": lgd_yoy,
            "peak_index": peak_val,
            "peak_date": peak_date,
            "drawdown_from_peak_pct": drawdown_pct,
            "annualized_vol_6m_pct": vol_6m,
            "rsi_14m": rsi_14m,
            "regime": regime,
        },
        "tier_drawdown_from_2022_peak_pct": tier_changes,
        "monthly_series": monthly.to_dict(orient="records"),
        "seasonality": build_seasonal_matrix(monthly),
        "drift_vs_training": drift,
        "recent_listings_summary": seg_summary,
        "sample_recent_listings": listings.sort_values("date", ascending=False).head(25).to_dict(orient="records"),
    }


def analyze_uploaded_csv(df_raw: pd.DataFrame, suite: Any, baseline: dict[str, Any]) -> dict[str, Any]:
    """Analyze user-uploaded recent diamond listings CSV for drift, distribution, and deal anomalies."""
    df = df_raw.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]

    # Flexible column alias mapping
    aliases = {
        "asking_price_usd": ["asking_price_usd", "asking_price", "price", "price_usd", "list_price", "amount"],
        "origin": ["origin", "type", "diamond_type", "source"],
        "cert": ["cert", "certificate", "lab", "grading_lab"],
    }
    for target, candidates in aliases.items():
        if target not in df.columns:
            for cand in candidates:
                if cand in df.columns:
                    df[target] = df[cand]
                    break

    required = ["carat", "cut", "color", "clarity"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing)}")

    # Clean valid rows
    df["carat"] = pd.to_numeric(df["carat"], errors="coerce")
    df["cut"] = df["cut"].astype(str).str.strip().str.title()
    df["color"] = df["color"].astype(str).str.strip().str.upper()
    df["clarity"] = df["clarity"].astype(str).str.strip().str.upper()
    if "origin" not in df.columns:
        df["origin"] = "natural"
    else:
        df["origin"] = df["origin"].astype(str).str.strip().str.lower().map(
            lambda x: "lab_grown" if "lab" in x or "lgd" in x or "cvd" in x or "hpht" in x else "natural"
        )
    if "cert" not in df.columns:
        df["cert"] = "GIA"

    valid_mask = (
        df["carat"].between(0.15, 10.0)
        & df["cut"].isin(CUT_ORDER)
        & df["color"].isin(list(COLOR_MAP.keys()))
        & df["clarity"].isin(list(CLARITY_MAP.keys()))
    )
    clean = df.loc[valid_mask].reset_index(drop=True)
    if clean.empty:
        raise ValueError("No valid diamond rows found after validating carat, cut, color, and clarity.")

    # Score up to 2000 rows cleanly
    sample = clean.head(2000).copy()
    preds = suite.predict_detailed(sample)
    cal_cache = {
        ("natural", "GIA"): get_market_calibration(1.0, "natural", "GIA"),
    }

    rows_out = []
    deal_counts = {"good_deal": 0, "fair": 0, "overpriced": 0}
    has_price = "asking_price_usd" in sample.columns

    for i, r in sample.iterrows():
        est_hist = preds[i]["estimate"]
        orig = str(r["origin"])
        cert = str(r["cert"])
        cal = get_market_calibration(float(r["carat"]), orig, cert, base_estimate=est_hist)
        est_mkt = est_hist * cal["calibration_factor"]
        lo_mkt = preds[i]["range_low"] * cal["calibration_factor"]
        hi_mkt = preds[i]["range_high"] * cal["calibration_factor"]

        asking = None
        diff_pct = None
        verdict = None
        if has_price and pd.notna(r["asking_price_usd"]):
            try:
                asking = float(r["asking_price_usd"])
                if asking > 0:
                    diff_pct = round((asking - est_mkt) / est_mkt * 100.0, 1)
                    verdict = "good_deal" if asking < lo_mkt else "overpriced" if asking > hi_mkt else "fair"
                    deal_counts[verdict] += 1
            except (TypeError, ValueError):
                asking = None

        rows_out.append({
            "carat": round(float(r["carat"]), 2),
            "cut": str(r["cut"]),
            "color": str(r["color"]),
            "clarity": str(r["clarity"]),
            "origin": orig,
            "market_fair_usd": round(est_mkt),
            "asking_price_usd": round(asking) if asking else None,
            "diff_pct": diff_pct,
            "verdict": verdict,
            "ppc_usd": round(est_mkt / float(r["carat"])),
        })

    drift = compute_drift_diagnostics(sample, baseline)
    df_out = pd.DataFrame(rows_out)

    # Top bargains (strictly below fair) and top overpriced (strictly above fair)
    scored_with_ask = df_out[df_out["diff_pct"].notna()]
    top_bargains = scored_with_ask[scored_with_ask["diff_pct"] < 0].sort_values("diff_pct").head(5).to_dict(orient="records")
    top_overpriced = scored_with_ask[scored_with_ask["diff_pct"] > 0].sort_values("diff_pct", ascending=False).head(5).to_dict(orient="records")

    return {
        "rows_parsed": int(len(df_raw)),
        "rows_valid": int(len(clean)),
        "rows_analyzed": int(len(sample)),
        "drift_vs_training": drift,
        "summary": {
            "median_market_fair_usd": round(float(df_out["market_fair_usd"].median())),
            "median_ppc_usd": round(float(df_out["ppc_usd"].median())),
            "natural_share_pct": round(float((df_out["origin"] == "natural").mean() * 100.0), 1),
            "deal_breakdown": deal_counts,
        },
        "top_bargains": top_bargains,
        "top_overpriced": top_overpriced,
        "scatter_points": df_out[["carat", "market_fair_usd", "asking_price_usd", "origin", "verdict"]].head(250).to_dict(orient="records"),
    }
