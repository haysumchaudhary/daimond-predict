"""Shared feature engineering and dual-mode ensemble model for Diamond AI."""
from __future__ import annotations

import numpy as np
import pandas as pd

CUT_ORDER = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR_ORDER = ["J", "I", "H", "G", "F", "E", "D"]
CLARITY_ORDER = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]

CUT_MAP = {v: i for i, v in enumerate(CUT_ORDER)}
COLOR_MAP = {v: i for i, v in enumerate(COLOR_ORDER)}
CLARITY_MAP = {v: i for i, v in enumerate(CLARITY_ORDER)}

FEATURES_4C = [
    "log_carat",
    "carat",
    "carat_sq",
    "cut_n",
    "color_n",
    "clarity_n",
    "grade_composite",
    "carat_x_clarity",
    "carat_x_color",
]

FEATURES_FULL = FEATURES_4C + [
    "depth",
    "table",
    "x",
    "y",
    "z",
    "log_vol",
    "lw_ratio",
    "depth_ratio",
    "carat_per_vol",
    "table_depth_ratio",
    "crown_balance",
]


def clean_training_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Deduplicate and remove physically impossible zero or extreme dimension outliers."""
    dedup = df.drop_duplicates().reset_index(drop=True)
    valid = (
        (dedup["carat"] >= 0.15)
        & (dedup["price"] > 0)
        & (dedup["x"] > 1.5)
        & (dedup["y"] > 1.5)
        & (dedup["z"] > 0.9)
        & (dedup["x"] < 15.0)
        & (dedup["y"] < 15.0)
        & (dedup["z"] < 10.0)
        & (dedup["depth"].between(45.0, 78.0))
        & (dedup["table"].between(45.0, 80.0))
    )
    cleaned = dedup.loc[valid].reset_index(drop=True)
    removed = len(df) - len(cleaned)
    return cleaned, removed


def build_features(df: pd.DataFrame, include_geometry: bool = True) -> pd.DataFrame:
    """Create monotonic, interaction, and geometric features from raw diamond attributes."""
    out = pd.DataFrame(index=df.index)
    carat = df["carat"].astype(float)
    cut_n = df["cut"].map(CUT_MAP).astype(float)
    color_n = df["color"].map(COLOR_MAP).astype(float)
    clarity_n = df["clarity"].map(CLARITY_MAP).astype(float)

    log_carat = np.log(np.maximum(carat, 0.05))
    out["log_carat"] = log_carat
    out["carat"] = carat
    out["carat_sq"] = carat ** 2
    out["cut_n"] = cut_n
    out["color_n"] = color_n
    out["clarity_n"] = clarity_n
    out["grade_composite"] = cut_n * 0.8 + color_n * 1.1 + clarity_n * 1.2
    out["carat_x_clarity"] = log_carat * (clarity_n + 1.0)
    out["carat_x_color"] = log_carat * (color_n + 1.0)

    if not include_geometry:
        return out[FEATURES_4C]

    depth = df["depth"].astype(float)
    table = df["table"].astype(float)
    x = df["x"].astype(float)
    y = df["y"].astype(float)
    z = df["z"].astype(float)
    volume = np.maximum(x * y * z, 1e-3)
    avg_diam = np.maximum((x + y) / 2.0, 1e-3)

    out["depth"] = depth
    out["table"] = table
    out["x"] = x
    out["y"] = y
    out["z"] = z
    out["log_vol"] = np.log(volume)
    out["lw_ratio"] = x / np.maximum(y, 1e-3)
    out["depth_ratio"] = z / avg_diam
    out["carat_per_vol"] = carat / volume
    out["table_depth_ratio"] = table / np.maximum(depth, 1.0)
    out["crown_balance"] = np.abs(depth - 61.5) + np.abs(table - 57.0)
    return out[FEATURES_FULL]


def estimate_default_geometry(carat: float, cut: str, geom_stats: dict) -> dict[str, float]:
    """Infer typical physical dimensions for a round diamond given carat and cut."""
    cut_stats = geom_stats.get(cut, geom_stats.get("Ideal", {"depth": 61.7, "table": 57.0}))
    depth = float(cut_stats["depth"])
    table = float(cut_stats["table"])
    # Round diamond diameter scales reliably with cube root of carat weight (~6.42 mm at 1.0 ct)
    diameter = 6.42 * (max(carat, 0.05) ** (1.0 / 3.0))
    z = diameter * (depth / 100.0)
    return {
        "depth": round(depth, 1),
        "table": round(table, 1),
        "x": round(diameter, 2),
        "y": round(diameter, 2),
        "z": round(z, 2),
    }


def compute_proportion_score(depth: float, table: float, x: float, y: float, z: float) -> dict:
    """Evaluate optical cut proportions against ideal round-brilliant benchmarks."""
    lw = x / max(y, 1e-3)
    sym_penalty = abs(lw - 1.0) * 180.0
    depth_penalty = abs(depth - 61.5) * 3.8
    table_penalty = abs(table - 57.0) * 2.5
    score = max(35.0, min(99.5, 99.0 - depth_penalty - table_penalty - sym_penalty))
    tier = "Signature Ideal" if score >= 90 else "Excellent" if score >= 80 else "Very Good" if score >= 68 else "Commercial"
    return {
        "proportion_score": round(score, 1),
        "proportion_tier": tier,
        "lw_ratio": round(lw, 3),
    }


class DiamondValuationSuite:
    """Dual-mode diamond valuation ensemble with conformalized quantile bounds."""

    def __init__(
        self,
        model_4c_hgb,
        model_4c_et,
        q10_4c,
        q90_4c,
        conformal_4c: float,
        model_full_hgb,
        model_full_et,
        q10_full,
        q90_full,
        conformal_full: float,
        geom_stats: dict,
        weights: tuple[float, float] = (0.58, 0.42),
    ):
        self.model_4c_hgb = model_4c_hgb
        self.model_4c_et = model_4c_et
        self.q10_4c = q10_4c
        self.q90_4c = q90_4c
        self.conformal_4c = float(conformal_4c)

        self.model_full_hgb = model_full_hgb
        self.model_full_et = model_full_et
        self.q10_full = q10_full
        self.q90_full = q90_full
        self.conformal_full = float(conformal_full)

        self.geom_stats = geom_stats
        self.weights = weights

    def _predict_log_blend(self, X: pd.DataFrame, full: bool) -> np.ndarray:
        w1, w2 = self.weights
        if full:
            return w1 * self.model_full_hgb.predict(X) + w2 * self.model_full_et.predict(X)
        return w1 * self.model_4c_hgb.predict(X) + w2 * self.model_4c_et.predict(X)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Sklearn-compatible point prediction (uses full geometry if all columns exist)."""
        has_geom = all(col in df.columns and df[col].notna().all() for col in ["depth", "table", "x", "y", "z"])
        X = build_features(df, include_geometry=has_geom)
        return np.exp(self._predict_log_blend(X, full=has_geom))

    def predict_detailed(self, df: pd.DataFrame) -> list[dict]:
        """Predict fair price and adaptive conformalized 80% bounds row-by-row or in batch."""
        has_geom_cols = all(col in df.columns for col in ["depth", "table", "x", "y", "z"])
        full_mask = (
            df[["depth", "table", "x", "y", "z"]].notna().all(axis=1).values
            if has_geom_cols
            else np.zeros(len(df), dtype=bool)
        )

        results: list[dict | None] = [None] * len(df)
        for full_flag in (False, True):
            idx = np.where(full_mask == full_flag)[0]
            if len(idx) == 0:
                continue
            sub = df.iloc[idx]
            X = build_features(sub, include_geometry=full_flag)
            log_est = self._predict_log_blend(X, full=full_flag)
            est = np.exp(log_est)

            q10_m = self.q10_full if full_flag else self.q10_4c
            q90_m = self.q90_full if full_flag else self.q90_4c
            conf = self.conformal_full if full_flag else self.conformal_4c

            raw_lo = np.exp(q10_m.predict(X))
            raw_hi = np.exp(q90_m.predict(X))
            # Conformalize around point estimate while preserving quantile asymmetry
            lo = np.minimum(est * 0.96, est - np.maximum(est - raw_lo, est * 0.04) * conf)
            hi = np.maximum(est * 1.04, est + np.maximum(raw_hi - est, est * 0.04) * conf)

            for pos, row_i in enumerate(idx):
                row = df.iloc[row_i]
                if full_flag:
                    geom_used = {
                        "depth": float(row["depth"]),
                        "table": float(row["table"]),
                        "x": float(row["x"]),
                        "y": float(row["y"]),
                        "z": float(row["z"]),
                    }
                else:
                    geom_used = estimate_default_geometry(float(row["carat"]), str(row["cut"]), self.geom_stats)
                prop = compute_proportion_score(**geom_used)
                results[row_i] = {
                    "estimate": float(est[pos]),
                    "range_low": float(max(50.0, lo[pos])),
                    "range_high": float(hi[pos]),
                    "mode": "full_geometry" if full_flag else "4c_core",
                    "geometry_used": geom_used,
                    **prop,
                }
        return [r for r in results if r is not None]

    def explain_stone(
        self,
        carat: float,
        cut: str,
        color: str,
        clarity: str,
        depth: float | None = None,
        table: float | None = None,
        x: float | None = None,
        y: float | None = None,
        z: float | None = None,
    ) -> dict:
        """Compute exact feature attribution vs same-carat mid-benchmark and a Color x Clarity grid."""
        use_geom = all(v is not None for v in (depth, table, x, y, z))
        base_row = {"carat": carat, "cut": cut, "color": color, "clarity": clarity}
        if use_geom:
            base_row.update({"depth": depth, "table": table, "x": x, "y": y, "z": z})

        # Reference mid-tier diamond of the exact same carat weight
        ref_geom = estimate_default_geometry(carat, "Very Good", self.geom_stats)
        ref_row = {"carat": carat, "cut": "Very Good", "color": "G", "clarity": "VS2"}
        if use_geom:
            ref_row.update(ref_geom)

        rows = [
            ref_row,
            {**ref_row, "cut": cut},
            {**ref_row, "cut": cut, "color": color},
            {**ref_row, "cut": cut, "color": color, "clarity": clarity},
            base_row,
        ]
        preds = self.predict(pd.DataFrame(rows))
        ref_price = float(preds[0])
        cut_delta = float(preds[1] - preds[0])
        color_delta = float(preds[2] - preds[1])
        clarity_delta = float(preds[3] - preds[2])
        geom_delta = float(preds[4] - preds[3]) if use_geom else 0.0

        # Build a 5x5 Color x Clarity sensitivity matrix centered near the selected diamond
        c_idx = COLOR_ORDER.index(color)
        cl_idx = CLARITY_ORDER.index(clarity)
        c_slice = COLOR_ORDER[max(0, min(len(COLOR_ORDER) - 5, c_idx - 2)) : max(5, min(len(COLOR_ORDER), c_idx + 3))]
        cl_slice = CLARITY_ORDER[max(0, min(len(CLARITY_ORDER) - 5, cl_idx - 2)) : max(5, min(len(CLARITY_ORDER), cl_idx + 3))]

        grid_rows = []
        for col_val in c_slice:
            for cla_val in cl_slice:
                r = {**base_row, "color": col_val, "clarity": cla_val}
                grid_rows.append(r)
        grid_preds = self.predict(pd.DataFrame(grid_rows))

        matrix = []
        k = 0
        for col_val in c_slice:
            row_cells = []
            for cla_val in cl_slice:
                row_cells.append({
                    "color": col_val,
                    "clarity": cla_val,
                    "price": round(float(grid_preds[k])),
                    "is_current": col_val == color and cla_val == clarity,
                })
                k += 1
            matrix.append({"color": col_val, "cells": row_cells})

        return {
            "reference_price": round(ref_price),
            "reference_spec": f"{carat:.2f}ct Very Good G VS2",
            "attributions": [
                {"factor": "Base Carat (G / VS2 / VG)", "delta_usd": round(ref_price), "kind": "base"},
                {"factor": f"Cut ({cut})", "delta_usd": round(cut_delta), "kind": "delta"},
                {"factor": f"Color ({color})", "delta_usd": round(color_delta), "kind": "delta"},
                {"factor": f"Clarity ({clarity})", "delta_usd": round(clarity_delta), "kind": "delta"},
                {"factor": "Geometry & Proportions", "delta_usd": round(geom_delta), "kind": "delta"},
            ],
            "sensitivity_clarities": cl_slice,
            "sensitivity_matrix": matrix,
        }
