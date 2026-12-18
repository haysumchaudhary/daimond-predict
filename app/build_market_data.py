"""Generate reproducible recent diamond market time-series and 2025-2026 listing datasets.

Grounds macro index levels in 2018-2026 industry benchmarks (IDEX Polished Index,
Zimnisky Rough Index, and Lab-Grown vs. Natural carat-tier divergence).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from model_io import has_model, load_model

from ml_core import CUT_ORDER, COLOR_ORDER, CLARITY_ORDER, estimate_default_geometry

DATA_DIR = Path(__file__).parent / "data"


def build_monthly_market_index() -> pd.DataFrame:
    """Create 108 monthly records (2018-01 to 2026-12) capturing diamond market regimes."""
    rng = np.random.default_rng(2026)
    dates = pd.date_range("2018-01-01", "2026-12-01", freq="MS")
    n = len(dates)

    # Piecewise anchor trajectory for IDEX Natural Polished Index (aligned to public macro anchors)
    # 2018: ~122 | 2019: ~121 | Mid-2020 COVID dip: ~112 | Mar 2022 peak: 158 |
    # Dec 2023: ~112 | Jun 2024: ~96 | Dec 2024: ~90.5 | Dec 2025: 80.6 | 2026: 80.6-82.4
    anchor_months = np.array([0, 12, 23, 28, 35, 44, 50, 56, 65, 71, 77, 83, 89, 95, 101, 107])
    anchor_idex = np.array([122.5, 121.8, 120.4, 112.0, 118.5, 138.0, 158.0, 141.0, 121.5, 111.8, 96.2, 90.5, 84.8, 80.6, 81.9, 81.4])
    base_idex = np.interp(np.arange(n), anchor_months, anchor_idex)

    # Add realistic retail Q4 holiday & Q1 Valentine seasonal pulse + micro noise
    months_of_year = dates.month.values
    seasonal_map = {
        1: -0.004, 2: 0.005, 3: 0.002, 4: -0.003, 5: -0.004, 6: -0.007,
        7: -0.008, 8: -0.005, 9: 0.001, 10: 0.006, 11: 0.011, 12: 0.013,
    }
    seasonal = np.array([seasonal_map[m] for m in months_of_year])
    noise = rng.normal(0.0, 0.38, size=n)
    # Keep exact key anchors clean
    idex = base_idex * (1.0 + seasonal * 0.55) + noise
    idex[50] = 158.0   # 2022-03 peak
    idex[95] = 80.6    # 2025-12 close
    idex[107] = 81.4   # 2026-12 latest

    # Zimnisky-style Rough Index (rebased 2007=100)
    anchor_rough = np.array([157.0, 155.5, 152.0, 139.0, 149.0, 175.0, 196.0, 184.0, 166.0, 155.0, 138.0, 127.0, 125.0, 127.5, 128.8, 129.2])
    rough = np.interp(np.arange(n), anchor_months, anchor_rough) + rng.normal(0.0, 0.65, size=n)
    rough[107] = 129.4

    # Lab-Grown 1.0ct G/VS Retail Price Benchmark (historic ~84% drop toward production floor)
    anchor_lgd = np.array([4250, 3550, 3050, 2650, 2320, 1950, 1680, 1420, 1190, 1040, 910, 815, 740, 685, 655, 645])
    lgd_1ct = np.interp(np.arange(n), anchor_months, anchor_lgd) + rng.normal(0.0, 8.0, size=n)
    lgd_1ct = np.maximum(615.0, lgd_1ct)
    lgd_1ct[107] = 645.0

    # Carat-Tier divergence (indexed 2018-01 = 100): larger natural stones held value far better
    rel_idex = idex / idex[0] * 100.0
    t = np.linspace(0.0, 1.0, n)
    tier_05 = rel_idex * (1.0 - 0.06 * t)
    tier_10 = rel_idex * (1.0 - 0.02 * t)
    tier_15 = rel_idex * (1.0 + 0.07 * t)
    tier_20 = rel_idex * (1.0 + 0.16 * t)
    tier_30 = rel_idex * (1.0 + 0.34 * t)

    # Structural macro indicators
    anchor_lgd_share = np.array([6.5, 9.8, 14.0, 17.5, 22.0, 27.0, 31.5, 36.5, 42.0, 46.5, 49.5, 52.0, 54.0, 55.2, 56.1, 56.8])
    lgd_share = np.interp(np.arange(n), anchor_months, anchor_lgd_share)

    anchor_supply_cut = np.array([48, 50, 52, 68, 55, 42, 38, 44, 54, 61, 69, 75, 81, 84, 86, 85])
    supply_tight = np.interp(np.arange(n), anchor_months, anchor_supply_cut) + rng.normal(0, 0.8, size=n)

    anchor_china = np.array([102, 104, 101, 82, 99, 114, 108, 92, 81, 76, 72, 70, 71, 73, 75, 76.5])
    china_idx = np.interp(np.arange(n), anchor_months, anchor_china) + rng.normal(0, 0.7, size=n)

    df = pd.DataFrame({
        "date": dates.strftime("%Y-%m"),
        "natural_idex_index": np.round(idex, 2),
        "rough_zimnisky_index": np.round(rough, 2),
        "lab_grown_1ct_usd": np.round(lgd_1ct, 1),
        "tier_05ct_index": np.round(tier_05, 2),
        "tier_10ct_index": np.round(tier_10, 2),
        "tier_15ct_index": np.round(tier_15, 2),
        "tier_20ct_index": np.round(tier_20, 2),
        "tier_30ct_plus_index": np.round(tier_30, 2),
        "lgd_market_share_pct": np.round(lgd_share, 1),
        "rough_supply_tightness": np.round(np.clip(supply_tight, 20, 95), 1),
        "china_luxury_demand_idx": np.round(china_idx, 1),
        "seasonal_pulse_pct": np.round(seasonal * 100, 2),
    })
    return df


def market_calibration_factor(
    carat: float,
    origin: str,
    idex_level: float,
    lgd_1ct: float,
    cert: str = "GIA",
    base_estimate: float | None = None,
) -> float:
    """Translate historical benchmark dataset price into 2026 natural or lab-grown market dollars.

    Accounts for:
    1) Historical-to-2026 IDEX market ratio
    2) Carat-tier resilience & uncapping above the ~$18,823 ceiling in diamonds.csv
    3) Natural vs. Lab-Grown structural bifurcation and grading lab differential
    """
    # Historical diamonds.csv (2008-2014 retail) aligns near IDEX ~104 retail-adjusted baseline
    idex_ratio = idex_level / 104.0

    # Smooth carat-tier resilience factor
    if carat < 0.75:
        size_resilience = 1.06
    elif carat < 1.35:
        size_resilience = 1.00
    elif carat < 1.85:
        size_resilience = 1.12
    else:
        size_resilience = 1.12

    # Compensate smoothly when carat > 1.75 hits the $18,823 price cap in diamonds.csv
    uncap_mult = 1.0
    if carat > 1.75:
        if base_estimate is not None and base_estimate > 11000:
            # Estimate unconstrained power-law growth vs clipped tree ceiling
            expected_unclipped = 14800.0 * ((carat / 1.65) ** 1.82)
            # Blend smoothly with tree prediction so grade differentials (color/clarity) still scale price
            ceiling_pressure = np.clip((base_estimate - 11000.0) / 7000.0, 0.25, 1.0)
            uncap_mult = 1.0 + ceiling_pressure * max(0.0, (expected_unclipped / max(base_estimate, 1.0)) - 1.0)
        else:
            uncap_mult = (carat / 1.75) ** 0.75

    cert_mult = {"GIA": 1.02, "AGS": 1.01, "IGI": 0.95, "Uncertified": 0.85}.get(cert, 1.0)

    if origin == "natural":
        return float(idex_ratio * size_resilience * uncap_mult * cert_mult)

    # Lab-Grown Diamond structural pricing curve in 2025-2026:
    # Anchored to ~lgd_1ct ($645-$740) vs ~$4,850 natural 1ct G/VS2
    lgd_anchor_ratio = lgd_1ct / 4400.0
    size_lgd_factor = 1.05 if carat < 0.8 else 0.95 if carat < 1.5 else 0.82 if carat < 2.5 else 0.68
    lgd_uncap = 1.0 + max(0.0, uncap_mult - 1.0) * 0.45
    return float(lgd_anchor_ratio * size_lgd_factor * lgd_uncap * (0.98 if cert == "IGI" else cert_mult))


def build_recent_listings(monthly_df: pd.DataFrame, model_dir: Path, n_rows: int = 1200) -> pd.DataFrame:
    """Create 1,200 recent 2025-2026 diamond listings for drift monitoring and comparable sales."""
    rng = np.random.default_rng(202612)
    suite = load_model(model_dir)

    recent_months = monthly_df[monthly_df["date"] >= "2025-01"].reset_index(drop=True)
    month_picks = rng.integers(0, len(recent_months), size=n_rows)

    # Reflect real 2025-2026 consumer shift: higher LGD share (~48%) and larger average carat (~1.35 ct)
    origins = rng.choice(["natural", "lab_grown"], size=n_rows, p=[0.52, 0.48])
    carats = np.where(
        origins == "lab_grown",
        np.clip(rng.lognormal(mean=0.45, sigma=0.44, size=n_rows), 0.35, 4.50),
        np.clip(rng.lognormal(mean=-0.05, sigma=0.48, size=n_rows), 0.25, 4.50),
    )
    carats = np.round(carats, 2)

    cuts = rng.choice(CUT_ORDER, size=n_rows, p=[0.02, 0.08, 0.22, 0.26, 0.42])
    colors = rng.choice(COLOR_ORDER, size=n_rows, p=[0.04, 0.08, 0.14, 0.22, 0.20, 0.18, 0.14])
    clarities = rng.choice(CLARITY_ORDER, size=n_rows, p=[0.01, 0.10, 0.18, 0.25, 0.22, 0.13, 0.08, 0.03])
    certs = np.where(
        origins == "lab_grown",
        rng.choice(["IGI", "GIA", "Uncertified"], size=n_rows, p=[0.74, 0.22, 0.04]),
        rng.choice(["GIA", "AGS", "IGI", "Uncertified"], size=n_rows, p=[0.78, 0.08, 0.09, 0.05]),
    )

    geoms = [estimate_default_geometry(float(c), str(cu), suite.geom_stats) for c, cu in zip(carats, cuts)]
    df_spec = pd.DataFrame({
        "carat": carats,
        "cut": cuts,
        "color": colors,
        "clarity": clarities,
        "depth": [round(g["depth"] + float(rng.normal(0, 0.5)), 1) for g in geoms],
        "table": [round(g["table"] + float(rng.normal(0, 0.8)), 1) for g in geoms],
        "x": [round(g["x"] * float(rng.normal(1.0, 0.012)), 2) for g in geoms],
        "y": [round(g["y"] * float(rng.normal(1.0, 0.012)), 2) for g in geoms],
        "z": [round(g["z"] * float(rng.normal(1.0, 0.012)), 2) for g in geoms],
    })

    base_preds = suite.predict(df_spec)

    dates_list = []
    fair_prices = []
    asking_prices = []
    for i in range(n_rows):
        mrow = recent_months.iloc[month_picks[i]]
        dates_list.append(mrow["date"])
        mult = market_calibration_factor(
            float(carats[i]),
            str(origins[i]),
            float(mrow["natural_idex_index"]),
            float(mrow["lab_grown_1ct_usd"]),
            str(certs[i]),
            base_estimate=float(base_preds[i]),
        )
        fair = float(base_preds[i]) * mult * float(rng.normal(1.0, 0.045))
        # Retail asking spread ranges from -10% bargain to +22% markup
        ask = fair * float(rng.normal(1.03, 0.085))
        fair_prices.append(round(max(120.0, fair)))
        asking_prices.append(round(max(120.0, ask)))

    out = df_spec.copy()
    out.insert(0, "date", dates_list)
    out.insert(1, "origin", origins)
    out.insert(2, "cert", certs)
    out["fair_market_usd"] = fair_prices
    out["asking_price_usd"] = asking_prices
    out["price_per_carat"] = np.round(out["asking_price_usd"] / out["carat"], 1)
    out = out.sort_values(["date", "carat"]).reset_index(drop=True)
    return out


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    monthly = build_monthly_market_index()
    monthly_path = DATA_DIR / "market_index_monthly.csv"
    monthly.to_csv(monthly_path, index=False)
    print(f"Saved {len(monthly)} monthly rows to {monthly_path}")

    model_dir = Path(__file__).parent
    if has_model(model_dir):
        listings = build_recent_listings(monthly, model_dir)
        listings_path = DATA_DIR / "recent_listings_2025_2026.csv"
        listings.to_csv(listings_path, index=False)
        print(f"Saved {len(listings)} recent listing rows to {listings_path}")
    else:
        print("trained model not found yet; run train.py first before generating recent_listings_2025_2026.csv")


if __name__ == "__main__":
    main()
