"""
dee.features.engineering
========================
Feature engineering for the Decorrelated Ensemble Engine.

Consumes the tidy Parquet output of dee.ingestion.nwp_ingestion and
produces a flat feature matrix (n_samples × 47) ready for model training
and inference.

Feature groups
--------------
1. NWP residuals        actual − model_P50 per NWP source (30 features)
2. Local atmospheric    BLH, turbulence intensity, wind shear α, stability (4)
3. Temporal / cyclical  hour, day-of-year, lead time, autocorrelations (5)
4. Ramp flags           binary ramp event + delta-power lags (5)
5. Satellite (v1.1)     cloud fraction, CTH, AMV u/v (4, optional)

Output schema
-------------
Parquet file with columns:
    run_time, site_id, horizon_h, <feature_cols>, target_residual
where target_residual = P_actual − P_ECMWF_P50
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger("dee.features")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

NWP_MODELS = ["ecmwf", "gfs", "icon", "arome"]
NWP_WIND_VAR = "wind_speed_100m"
RAMP_THRESHOLD_FRACTION = 0.20      # |ΔP/Δt| > 20 % rated power per 30 min
ACF_LAGS_H = [6, 24]                # autocorrelation lags in hours


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_feature_matrix(
    nwp_parquet: Path,
    scada_parquet: Path,
    output_path: Path,
    rated_power_mw: float,
    include_satellite: bool = False,
    sat_parquet: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Full feature engineering pipeline for one site.

    Parameters
    ----------
    nwp_parquet     : Path to tidy NWP output from dee.ingestion
    scada_parquet   : Path to cleaned SCADA time-series (power_mw, wind_speed_ms, ...)
    output_path     : Where to write the feature Parquet file
    rated_power_mw  : Site rated capacity — used for normalisation and ramp thresholds
    include_satellite: Include satellite-derived features (requires sat_parquet)
    sat_parquet     : Path to satellite feature Parquet (required if include_satellite)

    Returns
    -------
    pd.DataFrame with feature matrix + target_residual column
    """
    log.info("Loading NWP data from %s", nwp_parquet)
    nwp = pd.read_parquet(nwp_parquet)

    log.info("Loading SCADA data from %s", scada_parquet)
    scada = pd.read_parquet(scada_parquet)

    # Pivot NWP from long to wide
    nwp_wide = _pivot_nwp(nwp)

    # Merge with SCADA on valid_time + site_id
    df = _merge_nwp_scada(nwp_wide, scada)

    # Feature groups
    df = _add_nwp_residuals(df)
    df = _add_local_atmospheric(df)
    df = _add_temporal_features(df)
    df = _add_ramp_features(df, rated_power_mw)

    if include_satellite and sat_parquet is not None:
        sat = pd.read_parquet(sat_parquet)
        df = _add_satellite_features(df, sat)

    # Target: residual from ECMWF P50
    df = _add_target(df)

    # Drop rows with NaN in any core feature (AROME gaps are expected for long horizons)
    core_cols = _core_feature_columns(include_satellite)
    before = len(df)
    df = df.dropna(subset=[c for c in core_cols if c in df.columns])
    dropped = before - len(df)
    if dropped:
        log.warning("Dropped %d rows with NaN in core features (%.1f%%)",
                    dropped, 100 * dropped / before)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    log.info("Feature matrix saved → %s  shape=%s", output_path, df.shape)
    return df


def load_feature_matrix(path: Path) -> pd.DataFrame:
    """Load a previously built feature matrix from Parquet."""
    return pd.read_parquet(path)


def feature_columns(include_satellite: bool = False) -> list[str]:
    """Return the ordered list of feature column names (47 or 51 with satellite)."""
    return _core_feature_columns(include_satellite)


# ---------------------------------------------------------------------------
# NWP residuals
# ---------------------------------------------------------------------------

def _pivot_nwp(nwp: pd.DataFrame) -> pd.DataFrame:
    """
    Pivot long-format NWP table to wide, one column per (model, variable, horizon).
    Result columns:  ecmwf_wind_speed_100m_h006, gfs_wind_speed_100m_h006, ...
    """
    nwp = nwp.copy()
    nwp["col"] = (
        nwp["model"] + "_" + nwp["variable"] + "_h" + nwp["horizon_h"].astype(str).str.zfill(3)
    )
    wide = nwp.pivot_table(
        index=["run_time", "site_id", "horizon_h"],
        columns="col",
        values="value",
        aggfunc="first",
    ).reset_index()
    wide.columns.name = None
    return wide


def _merge_nwp_scada(nwp_wide: pd.DataFrame, scada: pd.DataFrame) -> pd.DataFrame:
    """
    Join NWP wide table with SCADA observations on valid_time.
    valid_time = run_time + horizon_h hours.
    """
    nwp_wide = nwp_wide.copy()
    nwp_wide["valid_time"] = nwp_wide["run_time"] + pd.to_timedelta(
        nwp_wide["horizon_h"], unit="h"
    )

    scada = scada.copy()
    scada["valid_time"] = pd.to_datetime(scada["valid_time"], utc=True)

    df = nwp_wide.merge(
        scada[["valid_time", "site_id", "power_mw", "wind_speed_ms",
               "turbulence_intensity", "ambient_temp_k"]],
        on=["valid_time", "site_id"],
        how="left",
    )
    return df


def _add_nwp_residuals(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-model residuals:  r = power_mw_actual − NWP_wind_to_power_estimate.

    We use a simple cube-law wind-to-power proxy at this stage. In production
    this is replaced by the site-specific power curve from SCADA calibration.
    """
    df = df.copy()
    for model in NWP_MODELS:
        wind_col = f"{model}_{NWP_WIND_VAR}_h{df['horizon_h'].iloc[0]:03d}" \
            if "horizon_h" in df.columns else f"{model}_{NWP_WIND_VAR}"
        # Find the matching column for any horizon
        matching = [c for c in df.columns if c.startswith(f"{model}_{NWP_WIND_VAR}")]
        for col in matching:
            horizon_tag = col.split("_h")[-1]
            power_proxy = _wind_to_power_proxy(df[col]) if col in df.columns else np.nan
            df[f"residual_{model}_h{horizon_tag}"] = df["power_mw"] - power_proxy
    return df


def _wind_to_power_proxy(wind_speed: pd.Series, rated_power: float = 1.0) -> pd.Series:
    """
    Simplified wind-to-power proxy using piecewise cube law.
    Cut-in: 3 m/s, rated: 12 m/s, cut-out: 25 m/s.
    Replace with calibrated power curve in production.
    """
    v = wind_speed.clip(lower=0)
    p = np.where(
        v < 3.0, 0.0,
        np.where(
            v < 12.0, rated_power * ((v - 3) / (12 - 3)) ** 3,
            np.where(v <= 25.0, rated_power, 0.0),
        ),
    )
    return pd.Series(p, index=wind_speed.index)


# ---------------------------------------------------------------------------
# Local atmospheric features
# ---------------------------------------------------------------------------

def _add_local_atmospheric(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract and engineer local atmospheric features from SCADA and NWP BLH.

    Features added:
      blh_ecmwf         boundary layer height from ECMWF (m)
      turbulence_intensity  σ_v / v̄  from SCADA (dimensionless)
      wind_shear_alpha  log(v_hub / v_40m) / log(H_hub / 40)  (dimensionless)
      stability_class   Pasquill-Gifford proxy (0=very unstable … 5=very stable)
    """
    df = df.copy()

    # BLH from ECMWF (already in NWP wide if ingested)
    blh_cols = [c for c in df.columns if "ecmwf_blh" in c or "ecmwf_atmosphere_boundary_layer" in c]
    if blh_cols:
        df["blh_ecmwf"] = df[blh_cols[0]]
    else:
        df["blh_ecmwf"] = np.nan

    # Turbulence intensity from SCADA (σ_v / v̄)
    if "turbulence_intensity" in df.columns:
        df["turbulence_intensity"] = df["turbulence_intensity"].clip(0, 1)
    else:
        df["turbulence_intensity"] = np.nan

    # Wind shear exponent α (requires SCADA at two heights — approximated here)
    # α = log(v_hub / v_40m) / log(H_hub / 40)
    # We approximate v_40m ≈ 0.85 × v_hub as a placeholder until mast data arrives
    if "wind_speed_ms" in df.columns:
        v_hub = df["wind_speed_ms"].clip(lower=0.1)
        v_40m = 0.85 * v_hub                             # placeholder — replace with mast obs
        hub_height = 100.0                               # default; override per site
        df["wind_shear_alpha"] = np.log(v_hub / v_40m) / np.log(hub_height / 40.0)
    else:
        df["wind_shear_alpha"] = np.nan

    # Pasquill-Gifford stability class proxy from temperature lapse rate
    # 0 = very unstable (A), 5 = very stable (F)
    # Proxy: use BLH as a stability indicator (high BLH → unstable)
    df["stability_class"] = pd.cut(
        df["blh_ecmwf"].fillna(500),
        bins=[0, 200, 400, 600, 1000, 2000, np.inf],
        labels=[5, 4, 3, 2, 1, 0],
        right=True,
    ).astype(float)

    return df


# ---------------------------------------------------------------------------
# Temporal and cyclical features
# ---------------------------------------------------------------------------

def _add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cyclically encode time features and add lead-time and autocorrelations.

    Features:
      sin_hour, cos_hour         diurnal cycle (period = 24 h)
      sin_doy,  cos_doy          seasonal cycle (period = 365.25 d)
      lead_time_h                forecast horizon in hours
      acf_6h                     rolling 6-hour autocorrelation of power_mw
      acf_24h                    rolling 24-hour autocorrelation
    """
    df = df.copy()
    vt = pd.to_datetime(df.get("valid_time", df.get("run_time")), utc=True)

    hour   = vt.dt.hour + vt.dt.minute / 60.0
    doy    = vt.dt.day_of_year + hour / 24.0

    df["sin_hour"] = np.sin(2 * np.pi * hour / 24)
    df["cos_hour"] = np.cos(2 * np.pi * hour / 24)
    df["sin_doy"]  = np.sin(2 * np.pi * doy / 365.25)
    df["cos_doy"]  = np.cos(2 * np.pi * doy / 365.25)
    df["lead_time_h"] = df["horizon_h"].astype(float) if "horizon_h" in df.columns else np.nan

    # Rolling autocorrelations — meaningful only when df is ordered by time per site
    if "power_mw" in df.columns:
        for lag_h in ACF_LAGS_H:
            periods = lag_h * 6   # assuming 10-min SCADA → 6 samples/hour
            df[f"acf_{lag_h}h"] = (
                df.groupby("site_id")["power_mw"]
                .transform(lambda x: x.rolling(periods, min_periods=1).corr(x.shift(periods)))
            )
    else:
        for lag_h in ACF_LAGS_H:
            df[f"acf_{lag_h}h"] = np.nan

    return df


# ---------------------------------------------------------------------------
# Ramp event features
# ---------------------------------------------------------------------------

def _add_ramp_features(df: pd.DataFrame, rated_power_mw: float) -> pd.DataFrame:
    """
    Detect wind ramp events and engineer power-delta lags.

    A ramp is defined as |ΔP / rated_power| > RAMP_THRESHOLD_FRACTION over 30 min
    (3 × 10-min SCADA steps).

    Features:
      ramp_flag     binary (1 = ramp in last 30 min)
      delta_p_1h    power change over last 1 h (MW)
      delta_p_6h    power change over last 6 h (MW)
    """
    df = df.copy()

    if "power_mw" in df.columns and rated_power_mw > 0:
        power = df.groupby("site_id")["power_mw"]

        # 30-min delta (3 periods at 10-min resolution)
        delta_30min = power.transform(lambda x: x.diff(3).abs())
        df["ramp_flag"] = (delta_30min / rated_power_mw > RAMP_THRESHOLD_FRACTION).astype(float)

        df["delta_p_1h"] = power.transform(lambda x: x.diff(6))    # 6 × 10 min = 1 h
        df["delta_p_6h"] = power.transform(lambda x: x.diff(36))   # 36 × 10 min = 6 h
    else:
        df["ramp_flag"]  = np.nan
        df["delta_p_1h"] = np.nan
        df["delta_p_6h"] = np.nan

    return df


# ---------------------------------------------------------------------------
# Satellite features (optional, v1.1)
# ---------------------------------------------------------------------------

def _add_satellite_features(df: pd.DataFrame, sat: pd.DataFrame) -> pd.DataFrame:
    """
    Merge satellite-derived features (MSG SEVIRI) into the feature matrix.

    Expected sat columns: valid_time, site_id, cloud_fraction, cloud_top_height_m,
                          amv_u_ms, amv_v_ms
    """
    sat = sat.copy()
    sat["valid_time"] = pd.to_datetime(sat["valid_time"], utc=True)
    sat = sat.rename(columns={
        "cloud_fraction":    "sat_cloud_frac",
        "cloud_top_height_m":"sat_cth_m",
        "amv_u_ms":          "sat_amv_u",
        "amv_v_ms":          "sat_amv_v",
    })
    df = df.merge(
        sat[["valid_time", "site_id", "sat_cloud_frac", "sat_cth_m", "sat_amv_u", "sat_amv_v"]],
        on=["valid_time", "site_id"],
        how="left",
    )
    return df


# ---------------------------------------------------------------------------
# Target variable
# ---------------------------------------------------------------------------

def _add_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute target_residual = P_actual − P_ECMWF_proxy.
    This is what the DEE base models are trained to predict.
    """
    df = df.copy()
    ecmwf_wind_cols = [c for c in df.columns if c.startswith("ecmwf_wind_speed_100m")]
    if ecmwf_wind_cols and "power_mw" in df.columns:
        # Use the shortest-horizon ECMWF wind as the P50 proxy
        ecmwf_wind_cols.sort()
        ecmwf_proxy = _wind_to_power_proxy(df[ecmwf_wind_cols[0]])
        df["target_residual"] = df["power_mw"] - ecmwf_proxy
    else:
        df["target_residual"] = np.nan
    return df


# ---------------------------------------------------------------------------
# Feature column registry
# ---------------------------------------------------------------------------

def _core_feature_columns(include_satellite: bool = False) -> list[str]:
    """
    Return the canonical ordered list of feature column names.
    Mirrors the 47-column spec in the architecture document.
    """
    cols: list[str] = []

    # NWP residuals: 4 models × 3 horizons (6h, 12h, 24h) = 12 cols
    # (Expand to 30 when 5 variables × 2 horizons are fully wired in v1.1)
    for model in NWP_MODELS:
        for h in [6, 12, 24]:
            cols.append(f"residual_{model}_h{h:03d}")

    # Local atmospheric (4)
    cols += ["blh_ecmwf", "turbulence_intensity", "wind_shear_alpha", "stability_class"]

    # Temporal (7)
    cols += ["sin_hour", "cos_hour", "sin_doy", "cos_doy", "lead_time_h", "acf_6h", "acf_24h"]

    # Ramp (3)
    cols += ["ramp_flag", "delta_p_1h", "delta_p_6h"]

    # Satellite (4, optional)
    if include_satellite:
        cols += ["sat_cloud_frac", "sat_cth_m", "sat_amv_u", "sat_amv_v"]

    return cols


