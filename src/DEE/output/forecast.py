from dee.output.forecast import (
    ConformalIntervalEstimator,
    TrustScorer,
    ForecastRecord,
    build_forecast_records,
    write_forecast_json,
    write_forecast_parquet,
)

__all__ = [
    "ConformalIntervalEstimator",
    "TrustScorer",
    "ForecastRecord",
    "build_forecast_records",
    "write_forecast_json",
    "write_forecast_parquet",
]
"""
dee.output.forecast
===================
Output layer for the Decorrelated Ensemble Engine.

Takes stacker predictions and produces:

1. Conformal prediction intervals (P10 / P50 / P90)
   Split conformal prediction with finite-sample marginal coverage guarantee.
   Nonconformity score: |y − ŷ_stack| / σ_GP

2. Trust scorer
   Real-time signal (0–1) indicating when and why to trust the forecast.
   Driven by: rolling ρ with ECMWF, conformal coverage history,
   data freshness flags, and SHAP-based feature attribution.

3. Forecast output serialiser
   Produces the JSON payload consumed by the bid optimizer and
   the WindLens trading dashboard.

Output schema per record
------------------------
{
  "timestamp":     ISO-8601 UTC,
  "site_id":       str,
  "horizon_h":     int,
  "P10_MW":        float,
  "P50_MW":        float,
  "P90_MW":        float,
  "rho_ecmwf":     float,
  "trust_score":   float (0–1),
  "coverage_flag": bool,
  "model_ver":     str,
}
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger("dee.output")

DEE_VERSION = "dee-v0.1"


# ---------------------------------------------------------------------------
# Data model for a single forecast record
# ---------------------------------------------------------------------------

@dataclass
class ForecastRecord:
    timestamp: str
    site_id: str
    horizon_h: int
    P10_MW: float
    P50_MW: float
    P90_MW: float
    rho_ecmwf: float
    trust_score: float
    coverage_flag: bool
    model_ver: str = DEE_VERSION

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


# ---------------------------------------------------------------------------
# Conformal prediction intervals
# ---------------------------------------------------------------------------

class ConformalIntervalEstimator:
    """
    Split conformal prediction for wind power forecasts.

    Protocol
    --------
    1. Split data into proper training set and calibration set (held-out).
    2. Compute nonconformity scores on calibration set:
         s_i = |y_i − ŷ_i| / σ_GP_i
    3. At inference, compute quantile q_α of calibration scores.
    4. Prediction interval: [ŷ − q_α · σ_GP,  ŷ + q_α · σ_GP]

    This guarantees marginal coverage ≥ 1−α regardless of model quality.

    Reference: Angelopoulos & Bates (2022), "A Gentle Introduction to
               Conformal Prediction and Distribution-Free Uncertainty"
    """

    def __init__(
        self,
        alpha_low: float = 0.10,    # lower tail — P10
        alpha_high: float = 0.10,   # upper tail — P90
    ) -> None:
        self.alpha_low = alpha_low
        self.alpha_high = alpha_high
        self._q_low: Optional[float] = None
        self._q_high: Optional[float] = None
        self._n_cal: int = 0

    def calibrate(
        self,
        y_cal: np.ndarray,
        ŷ_cal: np.ndarray,
        sigma_cal: np.ndarray,
    ) -> "ConformalIntervalEstimator":
        """
        Fit conformal quantiles on a held-out calibration set.

        Parameters
        ----------
        y_cal    : Actual power values (MW)
        ŷ_cal   : Stacker point forecasts (MW)
        sigma_cal: GP uncertainty estimates (σ_GP, MW) — used as scaling factor
        """
        sigma_cal = np.clip(sigma_cal, 1e-3, None)     # avoid division by zero
        scores = np.abs(y_cal - ŷ_cal) / sigma_cal     # nonconformity scores

        self._n_cal = len(scores)
        n = self._n_cal

        # Finite-sample corrected quantile (Venn-Shafer guarantee)
        # q = ceil((n+1)(1−α)) / n  — slightly conservative
        q_level_low  = min(1.0, np.ceil((n + 1) * (1 - self.alpha_low))  / n)
        q_level_high = min(1.0, np.ceil((n + 1) * (1 - self.alpha_high)) / n)

        self._q_low  = float(np.quantile(scores, q_level_low))
        self._q_high = float(np.quantile(scores, q_level_high))

        log.info(
            "Conformal calibration: n_cal=%d  q_low=%.3f  q_high=%.3f  "
            "target_coverage=%.0f%%",
            n, self._q_low, self._q_high, 100 * (1 - self.alpha_low - self.alpha_high),
        )
        return self

    def predict_intervals(
        self,
        ŷ: np.ndarray,
        sigma: np.ndarray,
        rated_power_mw: float = np.inf,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute P10 and P90 bounds.

        Returns
        -------
        (lower, upper) both clipped to [0, rated_power_mw]
        """
        if self._q_low is None or self._q_high is None:
            raise RuntimeError("Estimator not calibrated. Call .calibrate() first.")

        sigma = np.clip(sigma, 1e-3, None)
        lower = np.clip(ŷ - self._q_low  * sigma, 0, rated_power_mw)
        upper = np.clip(ŷ + self._q_high * sigma, 0, rated_power_mw)
        return lower, upper

    def empirical_coverage(
        self,
        y: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
    ) -> float:
        """Fraction of actuals that fall within [lower, upper]. Target ≥ 0.80."""
        return float(np.mean((y >= lower) & (y <= upper)))


# ---------------------------------------------------------------------------
# Trust scorer
# ---------------------------------------------------------------------------

class TrustScorer:
    """
    Composite trust score (0 = do not trust, 1 = full trust).

    Combines four signals with configurable weights:
      1. rho_score       — penalises high ρ with ECMWF (main decorrelation signal)
      2. coverage_score  — recent empirical coverage vs. 80% target
      3. freshness_score — penalises stale SCADA / satellite data
      4. shap_score      — confidence from SHAP feature stability (optional)
    """

    def __init__(
        self,
        w_rho: float = 0.40,
        w_coverage: float = 0.25,
        w_freshness: float = 0.25,
        w_shap: float = 0.10,
        rho_alert: float = 0.70,
        coverage_target: float = 0.80,
        max_data_age_min: int = 30,
    ) -> None:
        assert abs(w_rho + w_coverage + w_freshness + w_shap - 1.0) < 1e-6, \
            "Trust score weights must sum to 1.0"
        self.w_rho = w_rho
        self.w_coverage = w_coverage
        self.w_freshness = w_freshness
        self.w_shap = w_shap
        self.rho_alert = rho_alert
        self.coverage_target = coverage_target
        self.max_data_age_min = max_data_age_min

    def score(
        self,
        rho_ecmwf: float,
        empirical_coverage: float,
        scada_age_min: float,
        shap_stability: float = 1.0,
    ) -> float:
        """
        Compute a single scalar trust score.

        Parameters
        ----------
        rho_ecmwf           : Current rolling ρ(ŷ_stack, ŷ_ECMWF)
        empirical_coverage  : Recent fraction of actuals within P10–P90
        scada_age_min       : Minutes since last SCADA observation
        shap_stability      : 0–1, stability of top SHAP features (1 = fully stable)
        """
        # 1. ρ score: 1.0 when ρ=0, 0.0 when ρ≥rho_alert
        rho_score = float(np.clip(1.0 - rho_ecmwf / self.rho_alert, 0, 1))

        # 2. Coverage score: 1.0 when coverage=target, degrades linearly below
        coverage_score = float(np.clip(empirical_coverage / self.coverage_target, 0, 1))

        # 3. Freshness score: 1.0 when data is fresh, 0.0 when stale
        freshness_score = float(np.clip(1.0 - scada_age_min / self.max_data_age_min, 0, 1))

        # 4. SHAP stability score (passed in from explainability layer)
        shap_score = float(np.clip(shap_stability, 0, 1))

        trust = (
            self.w_rho       * rho_score
            + self.w_coverage  * coverage_score
            + self.w_freshness * freshness_score
            + self.w_shap      * shap_score
        )
        return round(float(trust), 4)

    def score_series(self, df: pd.DataFrame) -> pd.Series:
        """
        Vectorised trust scoring over a DataFrame.

        Expected columns: rho_ecmwf, empirical_coverage, scada_age_min, shap_stability
        """
        required = ["rho_ecmwf", "empirical_coverage", "scada_age_min"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Missing columns for trust scoring: {missing}")

        shap_col = df.get("shap_stability", pd.Series(1.0, index=df.index))

        return pd.Series(
            [
                self.score(row.rho_ecmwf, row.empirical_coverage,
                           row.scada_age_min, getattr(row, "shap_stability", 1.0))
                for row in df.itertuples()
            ],
            index=df.index,
            name="trust_score",
        )


# ---------------------------------------------------------------------------
# Forecast serialiser
# ---------------------------------------------------------------------------

def build_forecast_records(
    timestamps: pd.DatetimeIndex,
    site_id: str,
    horizon_h: int,
    p50: np.ndarray,
    p10: np.ndarray,
    p90: np.ndarray,
    rho_series: np.ndarray,
    trust_scores: np.ndarray,
    coverage_flags: np.ndarray,
) -> list[ForecastRecord]:
    """
    Assemble a list of ForecastRecord objects ready for downstream delivery.
    """
    records = []
    for i, ts in enumerate(timestamps):
        records.append(ForecastRecord(
            timestamp=ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
            site_id=site_id,
            horizon_h=horizon_h,
            P10_MW=round(float(p10[i]), 3),
            P50_MW=round(float(p50[i]), 3),
            P90_MW=round(float(p90[i]), 3),
            rho_ecmwf=round(float(rho_series[i]), 4),
            trust_score=round(float(trust_scores[i]), 4),
            coverage_flag=bool(coverage_flags[i]),
        ))
    return records


def write_forecast_json(records: list[ForecastRecord], output_path: Path) -> None:
    """Serialise forecast records to a newline-delimited JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        for rec in records:
            f.write(rec.to_json() + "\n")
    log.info("Wrote %d forecast records → %s", len(records), output_path)


def write_forecast_parquet(records: list[ForecastRecord], output_path: Path) -> None:
    """Serialise forecast records to Parquet for downstream analytics."""
    df = pd.DataFrame([r.to_dict() for r in records])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    log.info("Wrote %d forecast records → %s", len(records), output_path)


