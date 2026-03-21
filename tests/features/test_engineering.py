"""
Unit tests for dee.features.engineering
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dee.features.engineering import (
    _add_local_atmospheric,
    _add_nwp_residuals,
    _add_ramp_features,
    _add_target,
    _add_temporal_features,
    _core_feature_columns,
    _pivot_nwp,
    _wind_to_power_proxy,
    feature_columns,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def minimal_nwp_long() -> pd.DataFrame:
    """Long-format NWP table with two models and two horizons."""
    records = []
    for model in ["ecmwf", "gfs"]:
        for h in [6, 12]:
            for var in ["wind_speed_100m", "blh"]:
                records.append({
                    "run_time":      pd.Timestamp("2025-04-01", tz="UTC"),
                    "site_id":       "WF_CH_001",
                    "model":         model,
                    "horizon_h":     h,
                    "variable":      var,
                    "value":         10.0,
                    "coverage_flag": True,
                })
    return pd.DataFrame(records)


@pytest.fixture
def minimal_scada(n: int = 288) -> pd.DataFrame:
    """Synthetic 10-min SCADA time-series for one site (one day)."""
    rng = np.random.default_rng(99)
    times = pd.date_range("2025-04-01", periods=n, freq="10min", tz="UTC")
    return pd.DataFrame({
        "valid_time":           times,
        "site_id":              "WF_CH_001",
        "power_mw":             np.clip(20 + rng.normal(0, 3, n), 0, 50),
        "wind_speed_ms":        np.clip(8 + rng.normal(0, 1.5, n), 0, 25),
        "turbulence_intensity": np.clip(rng.uniform(0.05, 0.18, n), 0, 1),
        "ambient_temp_k":       273 + rng.uniform(0, 15, n),
    })


@pytest.fixture
def merged_df(minimal_nwp_long, minimal_scada) -> pd.DataFrame:
    """Wide NWP joined with SCADA — mimics intermediate pipeline state."""
    wide = _pivot_nwp(minimal_nwp_long)
    wide["valid_time"] = wide["run_time"] + pd.to_timedelta(wide["horizon_h"], unit="h")
    scada = minimal_scada
    df = wide.merge(
        scada[["valid_time", "site_id", "power_mw",
               "wind_speed_ms", "turbulence_intensity", "ambient_temp_k"]],
        on=["valid_time", "site_id"],
        how="left",
    )
    return df


# ---------------------------------------------------------------------------
# Wind-to-power proxy
# ---------------------------------------------------------------------------

class TestWindToPowerProxy:
    def test_below_cut_in_returns_zero(self):
        result = _wind_to_power_proxy(pd.Series([0.0, 1.0, 2.9]))
        assert (result == 0.0).all()

    def test_at_rated_speed_returns_rated(self):
        result = _wind_to_power_proxy(pd.Series([12.0]), rated_power=50.0)
        assert float(result.iloc[0]) == pytest.approx(50.0, rel=0.01)

    def test_above_cut_out_returns_zero(self):
        result = _wind_to_power_proxy(pd.Series([26.0, 30.0]))
        assert (result == 0.0).all()

    def test_within_range_monotone(self):
        v = pd.Series([4.0, 6.0, 8.0, 10.0, 11.0])
        p = _wind_to_power_proxy(v)
        assert (p.diff().dropna() >= 0).all()

    def test_negative_wind_clipped_to_zero(self):
        result = _wind_to_power_proxy(pd.Series([-5.0]))
        assert float(result.iloc[0]) == 0.0


# ---------------------------------------------------------------------------
# NWP pivot
# ---------------------------------------------------------------------------

class TestPivotNWP:
    def test_produces_wide_format(self, minimal_nwp_long):
        wide = _pivot_nwp(minimal_nwp_long)
        assert "run_time" in wide.columns
        assert "site_id" in wide.columns
        # Expect columns like ecmwf_wind_speed_100m_h006
        assert any("ecmwf_wind_speed_100m" in c for c in wide.columns)

    def test_no_duplicate_rows(self, minimal_nwp_long):
        wide = _pivot_nwp(minimal_nwp_long)
        key_cols = ["run_time", "site_id", "horizon_h"]
        assert wide.duplicated(subset=key_cols).sum() == 0


# ---------------------------------------------------------------------------
# NWP residuals
# ---------------------------------------------------------------------------

class TestAddNWPResiduals:
    def test_residual_columns_created(self, merged_df):
        df = _add_nwp_residuals(merged_df)
        residual_cols = [c for c in df.columns if c.startswith("residual_")]
        assert len(residual_cols) > 0

    def test_residuals_finite_when_data_present(self, merged_df):
        df = _add_nwp_residuals(merged_df.dropna())
        res_cols = [c for c in df.columns if c.startswith("residual_ecmwf")]
        for col in res_cols:
            finite = df[col].dropna()
            if len(finite):
                assert np.isfinite(finite.values).all()


# ---------------------------------------------------------------------------
# Local atmospheric features
# ---------------------------------------------------------------------------

class TestAddLocalAtmospheric:
    def test_all_atmos_columns_present(self, merged_df):
        df = _add_local_atmospheric(merged_df)
        for col in ["blh_ecmwf", "turbulence_intensity", "wind_shear_alpha", "stability_class"]:
            assert col in df.columns

    def test_turbulence_intensity_clipped(self, merged_df):
        df = _add_local_atmospheric(merged_df)
        ti = df["turbulence_intensity"].dropna()
        assert (ti >= 0).all() and (ti <= 1).all()

    def test_stability_class_in_valid_range(self, merged_df):
        df = _add_local_atmospheric(merged_df)
        sc = df["stability_class"].dropna()
        assert (sc >= 0).all() and (sc <= 5).all()


# ---------------------------------------------------------------------------
# Temporal features
# ---------------------------------------------------------------------------

class TestAddTemporalFeatures:
    def test_cyclical_columns_present(self, merged_df):
        df = _add_temporal_features(merged_df)
        for col in ["sin_hour", "cos_hour", "sin_doy", "cos_doy"]:
            assert col in df.columns

    def test_sin_cos_bounded(self, merged_df):
        df = _add_temporal_features(merged_df)
        for col in ["sin_hour", "cos_hour", "sin_doy", "cos_doy"]:
            vals = df[col].dropna()
            assert (vals >= -1).all() and (vals <= 1).all(), f"{col} out of [-1, 1]"

    def test_sin_cos_pythagorean(self, merged_df):
        """sin² + cos² = 1 for each cyclical pair."""
        df = _add_temporal_features(merged_df)
        for sin_col, cos_col in [("sin_hour", "cos_hour"), ("sin_doy", "cos_doy")]:
            total = df[sin_col] ** 2 + df[cos_col] ** 2
            np.testing.assert_allclose(total.values, 1.0, atol=1e-10)

    def test_lead_time_matches_horizon(self, merged_df):
        df = _add_temporal_features(merged_df)
        if "horizon_h" in df.columns and "lead_time_h" in df.columns:
            np.testing.assert_array_equal(df["lead_time_h"].values, df["horizon_h"].values)


# ---------------------------------------------------------------------------
# Ramp features
# ---------------------------------------------------------------------------

class TestAddRampFeatures:
    def test_ramp_flag_binary(self):
        times = pd.date_range("2025-04-01", periods=100, freq="10min", tz="UTC")
        df = pd.DataFrame({
            "site_id": "WF_CH_001",
            "power_mw": np.linspace(0, 50, 100),
            "horizon_h": 6,
            "valid_time": times,
        })
        df = _add_ramp_features(df, rated_power_mw=50.0)
        flags = df["ramp_flag"].dropna()
        assert set(flags.unique()).issubset({0.0, 1.0})

    def test_ramp_flag_triggered_on_large_step(self):
        """A sudden jump from 0 to 20 MW on a 50 MW site should flag a ramp."""
        rng = np.random.default_rng(0)
        power = np.full(50, 5.0)
        power[25:] = 25.0      # step > 20% of rated at step 25
        df = pd.DataFrame({
            "site_id": "WF_CH_001",
            "power_mw": power,
            "horizon_h": 6,
        })
        df = _add_ramp_features(df, rated_power_mw=50.0)
        assert df["ramp_flag"].sum() > 0

    def test_no_crash_on_missing_power(self):
        df = pd.DataFrame({"site_id": ["WF_CH_001"], "horizon_h": [6]})
        result = _add_ramp_features(df, rated_power_mw=50.0)
        assert "ramp_flag" in result.columns


# ---------------------------------------------------------------------------
# Target variable
# ---------------------------------------------------------------------------

class TestAddTarget:
    def test_target_column_created(self, merged_df):
        df = _add_target(merged_df)
        assert "target_residual" in df.columns

    def test_target_is_numeric(self, merged_df):
        df = _add_target(merged_df)
        assert pd.api.types.is_numeric_dtype(df["target_residual"])


# ---------------------------------------------------------------------------
# Feature column registry
# ---------------------------------------------------------------------------

class TestFeatureColumns:
    def test_returns_list(self):
        cols = feature_columns()
        assert isinstance(cols, list)
        assert len(cols) > 0

    def test_no_duplicates(self):
        cols = feature_columns()
        assert len(cols) == len(set(cols))

    def test_satellite_adds_four(self):
        base = feature_columns(include_satellite=False)
        with_sat = feature_columns(include_satellite=True)
        assert len(with_sat) == len(base) + 4

    def test_core_columns_present(self):
        cols = feature_columns()
        for expected in ["sin_hour", "cos_hour", "ramp_flag", "blh_ecmwf", "lead_time_h"]:
            assert expected in cols, f"Expected '{expected}' in feature columns"
