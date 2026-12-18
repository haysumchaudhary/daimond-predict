"""Diamond AI Quant & Valuation API.

Provides dual-mode 4C/Geometry ML pricing, 2026 Natural/Lab-Grown calibration,
statistical drift analysis, multi-model future price forecasting, and portfolio screening.

Run locally (from the project root):  uvicorn app.main:app --reload
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
# Make sibling modules (ml_core, market_engine, ...) importable no matter how the app is launched
# (`uvicorn app.main:app` from the project root, `uvicorn main:app` from inside app/, or Vercel).
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from forecast_engine import SCENARIO_PRESETS, forecast_stone_trajectory, run_backtest_validation
from market_engine import (
    analyze_market_overview,
    analyze_uploaded_csv,
    find_recent_comps,
    get_market_calibration,
    load_monthly_market,
)
from model_io import load_model
from ml_core import CLARITY_ORDER, COLOR_ORDER, CUT_ORDER, estimate_default_geometry

API_DIR = Path(__file__).resolve().parent
WEB_DIR = API_DIR.parent / "public"

app = FastAPI(title="Diamond AI — Quant Valuation & Forecast Engine", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Load artifacts relative to api directory regardless of CWD
model = load_model(API_DIR)
with open(API_DIR / "metrics.json", encoding="utf-8") as f:
    metrics = json.load(f)
with open(API_DIR / "baseline.json", encoding="utf-8") as f:
    baseline = json.load(f)

_MARKET_CACHE = analyze_market_overview(baseline)
_BACKTEST_CACHE = run_backtest_validation(load_monthly_market(), holdout_months=12)


class DiamondInput(BaseModel):
    """Validated diamond specification for single or batch appraisal."""

    carat: float = Field(ge=0.2, le=5.1, description="Weight of the diamond in carats")
    cut: Literal["Fair", "Good", "Very Good", "Premium", "Ideal"]
    color: Literal["D", "E", "F", "G", "H", "I", "J"]
    clarity: Literal["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]
    origin: Literal["natural", "lab_grown"] = "natural"
    cert: Literal["GIA", "AGS", "IGI", "Uncertified"] = "GIA"
    asking_price: Optional[float] = Field(default=None, gt=0, le=2_000_000)
    depth: Optional[float] = Field(default=None, ge=45.0, le=78.0)
    table: Optional[float] = Field(default=None, ge=45.0, le=80.0)
    x: Optional[float] = Field(default=None, ge=1.5, le=15.0)
    y: Optional[float] = Field(default=None, ge=1.5, le=15.0)
    z: Optional[float] = Field(default=None, ge=0.9, le=10.0)


class ForecastRequest(DiamondInput):
    """Parameters for future diamond price trajectory & macro scenario simulation."""

    horizon_months: int = Field(default=24, ge=3, le=36)
    scenario: Literal["base", "bull_supply", "bear_lgd", "custom"] = "base"
    supply_cut_delta: float = Field(default=0.0, ge=-30.0, le=40.0)
    lgd_pressure_delta: float = Field(default=0.0, ge=-30.0, le=40.0)
    demand_growth_delta: float = Field(default=0.0, ge=-30.0, le=40.0)


class CsvTextPayload(BaseModel):
    csv_text: str = Field(min_length=10, max_length=2_000_000)


class PortfolioBatchRequest(BaseModel):
    items: list[DiamondInput] = Field(min_length=1, max_length=60)
    horizon_months: int = Field(default=12, ge=3, le=36)
    scenario: Literal["base", "bull_supply", "bear_lgd", "custom"] = "base"


def _row_from_input(d: DiamondInput) -> dict:
    row = {"carat": d.carat, "cut": d.cut, "color": d.color, "clarity": d.clarity}
    if all(v is not None for v in (d.depth, d.table, d.x, d.y, d.z)):
        row.update({"depth": d.depth, "table": d.table, "x": d.x, "y": d.y, "z": d.z})
    return row


def _evaluate_diamond(d: DiamondInput, include_explanation: bool = True) -> dict:
    row = _row_from_input(d)
    det = model.predict_detailed(pd.DataFrame([row]))[0]
    hist_est = det["estimate"]
    hist_lo = det["range_low"]
    hist_hi = det["range_high"]

    cal = get_market_calibration(d.carat, origin=d.origin, cert=d.cert, base_estimate=hist_est)
    factor = cal["calibration_factor"]

    est = hist_est * factor
    low = hist_lo * factor
    high = hist_hi * factor

    verdict, diff_pct, savings_usd = None, None, None
    if d.asking_price is not None:
        diff_pct = round((d.asking_price - est) / est * 100.0, 1)
        savings_usd = round(est - d.asking_price)
        verdict = "good_deal" if d.asking_price < low else "overpriced" if d.asking_price > high else "fair"

    low_confidence = d.carat > metrics["rare_carat_above"]

    out = {
        "estimate": round(est),
        "range_low": round(low),
        "range_high": round(high),
        "historical_estimate": round(hist_est),
        "historical_range_low": round(hist_lo),
        "historical_range_high": round(hist_hi),
        "price_per_carat": round(est / d.carat),
        "asking_price": d.asking_price,
        "verdict": verdict,
        "difference_pct": diff_pct,
        "savings_usd": savings_usd,
        "low_confidence": low_confidence,
        "model": metrics["best_model"],
        "prediction_mode": det["mode"],
        "geometry_used": det["geometry_used"],
        "proportion_score": det["proportion_score"],
        "proportion_tier": det["proportion_tier"],
        "lw_ratio": det["lw_ratio"],
        "calibration": cal,
        "disclaimer": (
            "2026 market-calibrated ML valuation combining 53,764 training stones with IDEX/Zimnisky/LGD macro indices. "
            "Not a certified gemological appraisal."
        ),
    }

    if include_explanation:
        exp = model.explain_stone(
            carat=d.carat,
            cut=d.cut,
            color=d.color,
            clarity=d.clarity,
            depth=d.depth,
            table=d.table,
            x=d.x,
            y=d.y,
            z=d.z,
        )
        # Scale attribution & 5x5 sensitivity matrix into 2026 market dollars
        exp["reference_price"] = round(exp["reference_price"] * factor)
        for item in exp["attributions"]:
            item["delta_usd"] = round(item["delta_usd"] * factor)
        for m_row in exp["sensitivity_matrix"]:
            for cell in m_row["cells"]:
                cell["price"] = round(cell["price"] * factor)
        out["explanation"] = exp
        out["recent_comps"] = find_recent_comps(d.carat, d.cut, d.color, d.clarity, origin=d.origin, limit=6)

    return out


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metadata")
def metadata():
    """Return dropdown options, model metrics summary, scenario presets, and latest market anchor."""
    return {
        "cut": CUT_ORDER,
        "color": COLOR_ORDER[::-1],  # D (best) -> J
        "clarity": CLARITY_ORDER,
        "origins": ["natural", "lab_grown"],
        "certs": ["GIA", "AGS", "IGI", "Uncertified"],
        "model": metrics["best_model"],
        "typical_error_pct": metrics["median_error_pct"],
        "test_r2": metrics["test_r2"],
        "test_mean_error_usd": metrics["test_mean_error_usd"],
        "range_coverage": metrics["range_actually_covers"],
        "geom_stats": metrics["geom_stats"],
        "scenarios": SCENARIO_PRESETS,
        "market_snapshot": _MARKET_CACHE["snapshot"],
        "backtest_summary": {
            "mape_pct": _BACKTEST_CACHE["backtest_mape_pct"],
            "rmse": _BACKTEST_CACHE["backtest_rmse"],
            "directional_accuracy_pct": _BACKTEST_CACHE["directional_accuracy_pct"],
        },
    }


@app.get("/geometry-defaults")
def geometry_defaults(carat: float = 1.0, cut: Literal["Fair", "Good", "Very Good", "Premium", "Ideal"] = "Ideal"):
    """Estimate standard round-brilliant proportions for given carat and cut."""
    return estimate_default_geometry(carat, cut, metrics["geom_stats"])


@app.post("/predict")
def predict(d: DiamondInput):
    return _evaluate_diamond(d, include_explanation=True)


@app.post("/forecast/stone")
def forecast_stone(req: ForecastRequest):
    val = _evaluate_diamond(req, include_explanation=False)
    primary = forecast_stone_trajectory(
        current_market_price=float(val["estimate"]),
        carat=req.carat,
        origin=req.origin,
        horizon_months=req.horizon_months,
        scenario=req.scenario,
        supply_cut_delta=req.supply_cut_delta,
        lgd_pressure_delta=req.lgd_pressure_delta,
        demand_growth_delta=req.demand_growth_delta,
    )

    # Also generate opposite origin comparison curve for direct Natural vs Lab-Grown visualization
    other_origin = "lab_grown" if req.origin == "natural" else "natural"
    other_cert = "IGI" if other_origin == "lab_grown" else "GIA"
    other_cal = get_market_calibration(
        req.carat, origin=other_origin, cert=other_cert, base_estimate=float(val["historical_estimate"])
    )
    other_price = float(val["historical_estimate"]) * other_cal["calibration_factor"]
    other_fc = forecast_stone_trajectory(
        current_market_price=other_price,
        carat=req.carat,
        origin=other_origin,
        horizon_months=req.horizon_months,
        scenario=req.scenario,
        supply_cut_delta=req.supply_cut_delta,
        lgd_pressure_delta=req.lgd_pressure_delta,
        demand_growth_delta=req.demand_growth_delta,
        n_simulations=300,
    )

    return {
        "valuation": val,
        "forecast": primary,
        "comparison": {
            "origin": other_origin,
            "current_price_usd": other_fc["current_price_usd"],
            "p50_series": [pt["p50"] for pt in other_fc["forecast"]],
            "end_change_pct": other_fc["timing_signal"]["projected_end_change_pct"],
        },
        "backtest": _BACKTEST_CACHE,
    }


@app.get("/market/overview")
def market_overview():
    return {
        **_MARKET_CACHE,
        "backtest": _BACKTEST_CACHE,
    }


@app.post("/market/analyze-csv")
async def market_analyze_csv(request: Request):
    raw_bytes = await request.body()
    if len(raw_bytes) > 4_000_000:
        raise HTTPException(status_code=413, detail="CSV file too large (max 4 MB).")
    try:
        text = raw_bytes.decode("utf-8-sig")
        if text.lstrip().startswith("{"):
            text = json.loads(text).get("csv_text", "")
        df = pd.read_csv(io.StringIO(text))
        return analyze_uploaded_csv(df, model, baseline)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}") from exc


@app.post("/market/analyze-csv-text")
def market_analyze_csv_text(payload: CsvTextPayload):
    try:
        df = pd.read_csv(io.StringIO(payload.csv_text))
        return analyze_uploaded_csv(df, model, baseline)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV text: {exc}") from exc


@app.post("/portfolio/batch")
def portfolio_batch(req: PortfolioBatchRequest):
    evaluated = []
    total_fair = 0.0
    total_asking = 0.0
    asking_count = 0
    total_projected = 0.0
    verdict_counts = {"good_deal": 0, "fair": 0, "overpriced": 0, "no_asking": 0}

    for idx, item in enumerate(req.items):
        val = _evaluate_diamond(item, include_explanation=False)
        fc = forecast_stone_trajectory(
            current_market_price=float(val["estimate"]),
            carat=item.carat,
            origin=item.origin,
            horizon_months=req.horizon_months,
            scenario=req.scenario,
            n_simulations=250,
        )
        proj_end = fc["forecast"][-1]["p50"]
        proj_chg = fc["timing_signal"]["projected_end_change_pct"]

        total_fair += val["estimate"]
        total_projected += proj_end
        if item.asking_price is not None:
            total_asking += item.asking_price
            asking_count += 1
        v_key = val["verdict"] or "no_asking"
        verdict_counts[v_key] += 1

        evaluated.append({
            "index": idx + 1,
            "carat": item.carat,
            "cut": item.cut,
            "color": item.color,
            "clarity": item.clarity,
            "origin": item.origin,
            "cert": item.cert,
            "fair_usd": val["estimate"],
            "range_low": val["range_low"],
            "range_high": val["range_high"],
            "asking_usd": item.asking_price,
            "verdict": val["verdict"],
            "difference_pct": val["difference_pct"],
            "projected_usd": proj_end,
            "projected_chg_pct": proj_chg,
        })

    return {
        "count": len(evaluated),
        "horizon_months": req.horizon_months,
        "scenario": req.scenario,
        "summary": {
            "total_fair_usd": round(total_fair),
            "total_asking_usd": round(total_asking) if asking_count else None,
            "total_projected_usd": round(total_projected),
            "portfolio_projected_chg_pct": round((total_projected / max(total_fair, 1.0) - 1.0) * 100.0, 1),
            "verdict_counts": verdict_counts,
        },
        "items": evaluated,
    }


@app.get("/model/diagnostics")
def model_diagnostics():
    errs_df = pd.read_csv(API_DIR / "errors.csv")
    return {
        "metrics": metrics,
        "baseline": baseline,
        "errors_top50": errs_df.to_dict(orient="records"),
    }


# Locally, serve the web UI from FastAPI. On Vercel the platform serves `public/` from its CDN
# automatically (and docs say not to mount it), so skip the mount there.
if not os.environ.get("VERCEL") and (WEB_DIR / "index.html").exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
