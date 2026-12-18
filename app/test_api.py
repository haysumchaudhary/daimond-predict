"""Comprehensive API test suite for Diamond AI (pytest and standalone runnable)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi.testclient import TestClient  # noqa: E402
from main import app  # noqa: E402

client = TestClient(app)
GOOD = {"carat": 1.0, "cut": "Ideal", "color": "G", "clarity": "VS2"}


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_metadata_has_scenarios_and_market():
    r = client.get("/metadata")
    assert r.status_code == 200
    j = r.json()
    assert "Ideal" in j["cut"]
    assert "scenarios" in j and "base" in j["scenarios"]
    assert "market_snapshot" in j and j["market_snapshot"]["natural_idex_index"] > 50


def test_estimate_is_realistic():
    r = client.post("/predict", json=GOOD).json()
    assert 3000 < r["estimate"] < 8000
    assert r["range_low"] < r["estimate"] < r["range_high"]
    assert r["prediction_mode"] == "4c_core"
    assert len(r["recent_comps"]) >= 4
    assert len(r["explanation"]["attributions"]) == 5


def test_full_geometry_mode_and_lab_grown_discount():
    full_nat = client.post(
        "/predict",
        json={**GOOD, "depth": 61.6, "table": 56.5, "x": 6.42, "y": 6.44, "z": 3.96, "origin": "natural"},
    ).json()
    full_lgd = client.post(
        "/predict",
        json={**GOOD, "depth": 61.6, "table": 56.5, "x": 6.42, "y": 6.44, "z": 3.96, "origin": "lab_grown", "cert": "IGI"},
    ).json()
    assert full_nat["prediction_mode"] == "full_geometry"
    assert full_nat["proportion_score"] >= 85
    assert full_lgd["estimate"] < full_nat["estimate"] * 0.35


def test_bigger_diamond_costs_more():
    small = client.post("/predict", json=GOOD).json()["estimate"]
    big = client.post("/predict", json={**GOOD, "carat": 2.0}).json()["estimate"]
    huge = client.post("/predict", json={**GOOD, "carat": 3.0}).json()["estimate"]
    assert huge > big > small


def test_verdicts():
    est = client.post("/predict", json=GOOD).json()["estimate"]
    assert client.post("/predict", json={**GOOD, "asking_price": est * 0.5}).json()["verdict"] == "good_deal"
    assert client.post("/predict", json={**GOOD, "asking_price": est * 2}).json()["verdict"] == "overpriced"
    assert client.post("/predict", json={**GOOD, "asking_price": est}).json()["verdict"] == "fair"


def test_rare_big_diamond_flagged_low_confidence():
    assert client.post("/predict", json={**GOOD, "carat": 3.5}).json()["low_confidence"] is True


def test_bad_input_rejected():
    assert client.post("/predict", json={**GOOD, "cut": "Shiny"}).status_code == 422
    assert client.post("/predict", json={**GOOD, "carat": -1}).status_code == 422


def test_stone_forecast_scenarios():
    base = client.post("/forecast/stone", json={**GOOD, "horizon_months": 24, "scenario": "base"}).json()
    bull = client.post("/forecast/stone", json={**GOOD, "horizon_months": 24, "scenario": "bull_supply"}).json()
    bear = client.post("/forecast/stone", json={**GOOD, "horizon_months": 24, "scenario": "bear_lgd"}).json()

    assert len(base["forecast"]["forecast"]) == 24
    last_base = base["forecast"]["forecast"][-1]
    assert last_base["p10"] < last_base["p50"] < last_base["p90"]
    assert bull["forecast"]["forecast"][-1]["p50"] > base["forecast"]["forecast"][-1]["p50"]
    assert bear["forecast"]["forecast"][-1]["p50"] < base["forecast"]["forecast"][-1]["p50"]
    assert len(base["comparison"]["p50_series"]) == 24


def test_market_overview_and_backtest():
    r = client.get("/market/overview").json()
    assert len(r["monthly_series"]) == 108
    assert r["drift_vs_training"]["psi_carat"] > 0
    assert r["backtest"]["backtest_mape_pct"] < 15.0


def test_csv_analysis_endpoint():
    csv_sample = (
        "carat,cut,color,clarity,origin,asking_price\n"
        "1.02,Ideal,G,VS2,natural,3100\n"
        "1.50,Premium,F,VVS2,natural,16500\n"
        "2.10,Ideal,E,VS1,lab_grown,2400\n"
    )
    r = client.post("/market/analyze-csv-text", json={"csv_text": csv_sample})
    assert r.status_code == 200
    j = r.json()
    assert j["rows_analyzed"] == 3
    assert j["summary"]["deal_breakdown"]["good_deal"] >= 1


def test_portfolio_batch_and_diagnostics():
    batch = client.post(
        "/portfolio/batch",
        json={
            "items": [
                {**GOOD, "asking_price": 4500},
                {"carat": 1.8, "cut": "Premium", "color": "F", "clarity": "VS1", "origin": "lab_grown", "asking_price": 1950},
            ],
            "horizon_months": 12,
            "scenario": "base",
        },
    )
    assert batch.status_code == 200
    bj = batch.json()
    assert bj["count"] == 2
    assert bj["summary"]["total_fair_usd"] > 5000

    diag = client.get("/model/diagnostics")
    assert diag.status_code == 200
    assert len(diag.json()["errors_top50"]) == 50


if __name__ == "__main__":
    tests = [obj for name, obj in list(globals().items()) if name.startswith("test_") and callable(obj)]
    for fn in tests:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\nAll {len(tests)} tests passed!")
