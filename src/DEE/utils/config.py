"""
dee.utils.config
================
Typed configuration models using Pydantic v2.

All configuration is loaded from YAML files (never from environment variables
directly, except for secrets).  The hierarchy is:

    1. configs/defaults.yaml       — project-wide defaults (committed)
    2. configs/sites_<env>.yaml    — environment-specific overrides (not committed)
    3. Environment variables       — secrets only (ECMWF_KEY, MF_API_KEY, etc.)

Usage
-----
    from dee.utils.config import load_config, DEEConfig

    cfg = load_config("configs/sites_example.yaml")
    print(cfg.ingestion.waterfall_deadline_min)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------

class SiteModel(BaseModel):
    site_id: str
    name: str = ""
    lat: float = Field(..., ge=-90, le=90)
    lon: float = Field(..., ge=-180, le=180)
    hub_height_m: float = Field(..., gt=0, le=300)
    rated_power_mw: float = Field(..., gt=0)
    scada_endpoint: Optional[str] = None
    timezone: str = "UTC"


class IngestionModel(BaseModel):
    run_times_utc: list[int] = [0, 6, 12, 18]
    horizons_h: list[int] = [6, 12, 24, 48]
    waterfall_deadline_min: int = Field(45, gt=0, le=120)
    poll_interval_s: int = Field(60, gt=0)
    use_ecmwf: bool = True
    use_gfs: bool = True
    use_icon: bool = True
    use_arome: bool = True

    @field_validator("run_times_utc")
    @classmethod
    def valid_run_times(cls, v: list[int]) -> list[int]:
        if not all(0 <= h <= 23 for h in v):
            raise ValueError("run_times_utc must all be in [0, 23]")
        return sorted(v)

    @field_validator("horizons_h")
    @classmethod
    def valid_horizons(cls, v: list[int]) -> list[int]:
        if not all(h > 0 for h in v):
            raise ValueError("horizons_h must all be positive")
        return sorted(v)


class QualityModel(BaseModel):
    max_missing_fraction: float = Field(0.05, gt=0, lt=1)
    wind_speed_max_ms: float = Field(50.0, gt=0)
    blh_min_m: float = Field(10.0, ge=0)
    blh_max_m: float = Field(5000.0, gt=0)


class MarketModel(BaseModel):
    alpha_over: float = Field(10.0, ge=0)
    alpha_under: float = Field(80.0, ge=0)
    gate_closure_h: float = Field(1.0, ge=0)
    min_bid_mw: float = 0.0
    max_bid_mw: float = Field(500.0, gt=0)
    ramp_limit_mw_h: float = Field(50.0, gt=0)
    settlement_period_min: int = Field(15, ge=5)
    spot_price_chf_mwh: float = Field(60.0, gt=0)


class RebalancingModel(BaseModel):
    revision_threshold: float = Field(1.0, gt=0)
    trust_floor: float = Field(0.55, ge=0, le=1)
    transaction_cost_chf: float = Field(50.0, ge=0)
    max_corrections_per_period: int = Field(3, ge=0)
    cadence_min: int = Field(15, ge=1)


class ModelHparamsModel(BaseModel):
    """XGBoost / LSTM training hyperparameters."""
    xgb_max_depth: int = Field(6, ge=1, le=15)
    xgb_lr: float = Field(0.05, gt=0, le=1)
    xgb_n_estimators: int = Field(500, gt=0)
    xgb_colsample_bytree: float = Field(0.8, gt=0, le=1)
    xgb_subsample: float = Field(0.8, gt=0, le=1)
    lstm_hidden_size: int = Field(128, gt=0)
    lstm_num_layers: int = Field(2, ge=1)
    lstm_dropout: float = Field(0.2, ge=0, lt=1)
    lstm_lr: float = Field(1e-3, gt=0)
    lstm_n_epochs: int = Field(50, gt=0)
    lstm_batch_size: int = Field(256, gt=0)
    stacker_rho_target: float = Field(0.50, gt=0, le=1)
    stacker_rho_alert: float = Field(0.70, gt=0, le=1)


class PathsModel(BaseModel):
    data_root: Path = Path("data")
    nwp_raw: Path = Path("data/nwp_raw")
    nwp_cache: Path = Path("data/nwp_cache")
    features: Path = Path("data/features")
    models: Path = Path("data/models")
    forecasts: Path = Path("data/forecasts")
    bids: Path = Path("data/bids")


# ---------------------------------------------------------------------------
# Top-level config
# ---------------------------------------------------------------------------

class DEEConfig(BaseModel):
    """
    Full DEE pipeline configuration.

    Loaded from a YAML file via load_config().
    Secrets are injected from environment variables by DEESecrets.
    """
    sites: list[SiteModel]
    ingestion: IngestionModel = IngestionModel()
    quality: QualityModel = QualityModel()
    market: MarketModel = MarketModel()
    rebalancing: RebalancingModel = RebalancingModel()
    hparams: ModelHparamsModel = ModelHparamsModel()
    paths: PathsModel = PathsModel()

    @model_validator(mode="after")
    def check_arome_horizons(self) -> "DEEConfig":
        """AROME only covers D+0..D+2 — warn if longer horizons are requested with AROME on."""
        if self.ingestion.use_arome:
            long_h = [h for h in self.ingestion.horizons_h if h > 48]
            if long_h:
                import warnings
                warnings.warn(
                    f"AROME is enabled but horizons {long_h} exceed its 48h range. "
                    "AROME will only contribute to horizons ≤ 48h.",
                    UserWarning, stacklevel=2,
                )
        return self


# ---------------------------------------------------------------------------
# Secrets (from environment — never from YAML)
# ---------------------------------------------------------------------------

class DEESecrets(BaseSettings):
    """
    Secrets loaded from environment variables.
    Set these in your shell or CI environment — never in YAML files.

    Required for production:
        ECMWF API key is read from ~/.ecmwfapirc (see README).
        MF_API_KEY: Météo-France public API key
    """
    model_config = SettingsConfigDict(env_prefix="DEE_", case_sensitive=False)

    mf_api_key: str = ""
    log_level: str = "INFO"
    environment: str = "development"   # development | staging | production


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def load_config(path: str | Path) -> DEEConfig:
    """
    Load and validate a DEE configuration YAML file.

    Parameters
    ----------
    path : Path to the YAML config file (e.g. configs/sites_example.yaml)

    Returns
    -------
    Validated DEEConfig instance

    Raises
    ------
    FileNotFoundError  : Config file does not exist
    pydantic.ValidationError : Config fails schema validation
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p.resolve()}")

    with open(p) as f:
        raw = yaml.safe_load(f)

    return DEEConfig.model_validate(raw)


def load_secrets() -> DEESecrets:
    """Load secrets from environment variables."""
    return DEESecrets()  # type: ignore[call-arg]


