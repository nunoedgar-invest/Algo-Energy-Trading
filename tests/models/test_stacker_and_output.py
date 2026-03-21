"""
Unit tests for dee.models.stacker and dee.output.forecast
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dee.models.stacker import DecorrelationStacker, StackerConfig, _pearson_r
from dee.output.forecast import (
    ConformalIntervalEstimator,
    ForecastRecord,
    TrustScorer,
    build_forecast_records,
)


# ── helpers ──────────────────────────────────────────────────────────────────

def _synthetic_base_preds(
    n: int = 200,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Generate synthetic base model predictions and ground truth."""
    rng = np.random.default_rng(seed)
    actual = 20 + 5 * np.sin(np.linspace(0, 4 * np.pi, n)) + rng.normal(0, 2, n)
    ecmwf  = actual + rng.normal(0, 3, n)    # correlated with actual

    base_preds = pd.DataFrame({
        "xgb_pred":  actual + rng.normal(0, 1.5, n),
        "lstm_pred": actual + rng.normal(0, 2.0, n),
        "gp_mean":   actual + rng.normal(0, 2.5, n),
    })
    return base_preds, pd.Series(actual), pd.Series(ecmwf)


# ── Pearson r helper ─────────────────────────────────────────────────────────

class TestPearsonR:
    def test_identical_series_returns_one(self):
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        assert _pearson_r(a, a) == pytest.approx(1.0, abs=1e-6)

    def test_opposite_series_returns_neg_one(self):
        a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        assert _pearson_r(a, -a) == pytest.approx(-1.0, abs=1e-6)

    def test_independent_near_zero(self):
        rng = np.random.default_rng(0)
        a = rng.normal(0, 1, 1000)
        b = rng.normal(0, 1, 1000)
        assert abs(_pearson_r(a, b)) < 0.1

    def test_constant_series_returns_zero(self):
        a = np.ones(10)
        b = np.arange(10, dtype=float)
        assert _pearson_r(a, b) == pytest.approx(0.0)


# ── DecorrelationStacker ──────────────────────────────────────────────────────

class TestDecorrelationStacker:
    def test_fit_returns_result(self):
        preds, y, ref = _synthetic_base_preds()
        stacker = DecorrelationStacker(StackerConfig(rho_target=0.9))
        result = stacker.fit(preds, y, ref)
        assert result is not None
        assert set(result.weights.keys()) == {"xgb_pred", "lstm_pred", "gp_mean"}

    def test_weights_sum_to_one(self):
        preds, y, ref = _synthetic_base_preds()
        stacker = DecorrelationStacker(StackerConfig(rho_target=0.9))
        result = stacker.fit(preds, y, ref)
        assert sum(result.weights.values()) == pytest.approx(1.0, abs=1e-5)

    def test_weights_non_negative(self):
        preds, y, ref = _synthetic_base_preds()
        stacker = DecorrelationStacker(StackerConfig(rho_target=0.9))
        result = stacker.fit(preds, y, ref)
        assert all(w >= -1e-8 for w in result.weights.values())

    def test_predict_returns_correct_shape(self):
        preds, y, ref = _synthetic_base_preds()
        stacker = DecorrelationStacker(StackerConfig(rho_target=0.9))
        stacker.fit(preds, y, ref)
        out = stacker.predict(preds)
        assert out.shape == (len(preds),)

    def test_predict_non_negative(self):
        preds, y, ref = _synthetic_base_preds()
        stacker = DecorrelationStacker(StackerConfig(rho_target=0.9))
        stacker.fit(preds, y, ref)
        out = stacker.predict(preds)
        assert np.all(out >= 0)

    def test_unfitted_predict_raises(self):
        stacker = DecorrelationStacker()
        with pytest.raises(RuntimeError, match="not fitted"):
            stacker.predict(pd.DataFrame({"xgb_pred": [1.0]}))

    def test_tight_rho_constraint_logs_warning(self, caplog):
        import logging
        preds, y, ref = _synthetic_base_preds()
        stacker = DecorrelationStacker(StackerConfig(rho_target=0.0, lambda_n_steps=3))
        with caplog.at_level(logging.WARNING, logger="dee.models.stacker"):
            stacker.fit(preds, y, ref)
        assert any("NOT satisfied" in r.message for r in caplog.records)

    def test_save_load_roundtrip(self, tmp_path):
        preds, y, ref = _synthetic_base_preds()
        cfg = StackerConfig(rho_target=0.9, model_dir=tmp_path / "stacker")
        stacker = DecorrelationStacker(cfg)
        stacker.fit(preds, y, ref)
        stacker.save("test")

        stacker2 = DecorrelationStacker(cfg)
        stacker2.load("test")
        np.testing.assert_allclose(stacker.predict(preds), stacker2.predict(preds), rtol=1e-5)

    def test_monitor_rho_returns_series(self):
        preds, y, ref = _synthetic_base_preds()
        stacker = DecorrelationStacker(StackerConfig(rho_target=0.9))
        stacker.fit(preds, y, ref)
        ŷ = pd.Series(stacker.predict(preds))
        rho = stacker.monitor_rho(ŷ, pd.Series(ref.values[:len(ŷ)]), window=10)
        assert isinstance(rho, pd.Series)
        assert len(rho) == len(ŷ)


# ── ConformalIntervalEstimator ────────────────────────────────────────────────

class TestConformalIntervalEstimator:
    def _calibrated(self, n: int = 300) -> tuple[ConformalIntervalEstimator, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(1)
        y = rng.uniform(0, 50, n)
        ŷ = y + rng.normal(0, 3, n)
        sigma = rng.uniform(1, 5, n)
        est = ConformalIntervalEstimator(alpha_low=0.10, alpha_high=0.10)
        est.calibrate(y, ŷ, sigma)
        return est, ŷ, sigma

    def test_calibrate_sets_quantiles(self):
        est, _, _ = self._calibrated()
        assert est._q_low is not None and est._q_low > 0
        assert est._q_high is not None and est._q_high > 0

    def test_lower_leq_upper(self):
        est, ŷ, sigma = self._calibrated()
        lower, upper = est.predict_intervals(ŷ, sigma)
        assert np.all(lower <= upper)

    def test_intervals_non_negative(self):
        est, ŷ, sigma = self._calibrated()
        lower, upper = est.predict_intervals(ŷ, sigma)
        assert np.all(lower >= 0)

    def test_empirical_coverage_near_target(self):
        rng = np.random.default_rng(2)
        n_cal, n_test = 1000, 500
        y_all = rng.uniform(0, 50, n_cal + n_test)
        ŷ_all = y_all + rng.normal(0, 3, n_cal + n_test)
        sigma_all = np.full(n_cal + n_test, 3.0)
        est = ConformalIntervalEstimator()
        est.calibrate(y_all[:n_cal], ŷ_all[:n_cal], sigma_all[:n_cal])
        lower, upper = est.predict_intervals(ŷ_all[n_cal:], sigma_all[n_cal:])
        cov = est.empirical_coverage(y_all[n_cal:], lower, upper)
        assert cov >= 0.75  # should be ≥ 80% by construction

    def test_uncalibrated_raises(self):
        est = ConformalIntervalEstimator()
        with pytest.raises(RuntimeError, match="not calibrated"):
            est.predict_intervals(np.array([10.0]), np.array([1.0]))


# ── TrustScorer ───────────────────────────────────────────────────────────────

class TestTrustScorer:
    def test_perfect_conditions_returns_high_score(self):
        ts = TrustScorer()
        score = ts.score(rho_ecmwf=0.0, empirical_coverage=0.85,
                         scada_age_min=0, shap_stability=1.0)
        assert score > 0.9

    def test_high_rho_lowers_score(self):
        ts = TrustScorer()
        s_low  = ts.score(rho_ecmwf=0.1, empirical_coverage=0.85, scada_age_min=0)
        s_high = ts.score(rho_ecmwf=0.65, empirical_coverage=0.85, scada_age_min=0)
        assert s_high < s_low

    def test_stale_data_lowers_score(self):
        ts = TrustScorer()
        s_fresh = ts.score(rho_ecmwf=0.3, empirical_coverage=0.82, scada_age_min=0)
        s_stale = ts.score(rho_ecmwf=0.3, empirical_coverage=0.82, scada_age_min=29)
        assert s_stale < s_fresh

    def test_score_bounded(self):
        ts = TrustScorer()
        for _ in range(50):
            score = ts.score(
                rho_ecmwf=np.random.uniform(0, 1),
                empirical_coverage=np.random.uniform(0, 1),
                scada_age_min=np.random.uniform(0, 60),
                shap_stability=np.random.uniform(0, 1),
            )
            assert 0.0 <= score <= 1.0

    def test_weights_must_sum_to_one(self):
        with pytest.raises(AssertionError):
            TrustScorer(w_rho=0.5, w_coverage=0.5, w_freshness=0.5, w_shap=0.5)


# ── ForecastRecord ────────────────────────────────────────────────────────────

class TestForecastRecord:
    def test_to_dict_has_required_keys(self):
        rec = ForecastRecord(
            timestamp="2025-04-01T06:00:00+00:00",
            site_id="WF_CH_001",
            horizon_h=6,
            P10_MW=10.0, P50_MW=18.5, P90_MW=25.0,
            rho_ecmwf=0.43,
            trust_score=0.81,
            coverage_flag=True,
        )
        d = rec.to_dict()
        for key in ["timestamp", "site_id", "horizon_h",
                    "P10_MW", "P50_MW", "P90_MW",
                    "rho_ecmwf", "trust_score", "coverage_flag", "model_ver"]:
            assert key in d

    def test_to_json_is_valid(self):
        import json
        rec = ForecastRecord(
            timestamp="2025-04-01T06:00:00+00:00",
            site_id="WF_CH_001", horizon_h=6,
            P10_MW=10.0, P50_MW=18.5, P90_MW=25.0,
            rho_ecmwf=0.43, trust_score=0.81, coverage_flag=True,
        )
        parsed = json.loads(rec.to_json())
        assert parsed["P50_MW"] == 18.5

    def test_build_forecast_records_length(self):
        n = 5
        ts = pd.date_range("2025-04-01", periods=n, freq="6h", tz="UTC")
        records = build_forecast_records(
            timestamps=ts,
            site_id="WF_CH_001",
            horizon_h=6,
            p50=np.full(n, 18.5),
            p10=np.full(n, 10.0),
            p90=np.full(n, 25.0),
            rho_series=np.full(n, 0.43),
            trust_scores=np.full(n, 0.81),
            coverage_flags=np.ones(n, dtype=bool),
        )
        assert len(records) == n
        assert all(isinstance(r, ForecastRecord) for r in records)
