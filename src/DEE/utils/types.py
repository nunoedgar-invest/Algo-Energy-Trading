"""
dee.utils.types
===============
Shared typed data models used across dee modules.

All domain types are defined here to prevent circular imports and provide
a single source of truth for inter-module data contracts.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# NWP / forecast types
# ---------------------------------------------------------------------------

class NWPRecord(BaseModel):
    """A single NWP grid-point observation at a site."""
    run_time: datetime
    site_id: str
    model: str
    horizon_h: int = Field(..., ge=0)
    variable: str
    value: float
    coverage_flag: bool = True


class ForecastQuantiles(BaseModel):
    """DEE output quantiles for a single site × horizon."""
    timestamp: datetime
    site_id: str
    horizon_h: int = Field(..., ge=0)
    P10_MW: float = Field(..., ge=0)
    P50_MW: float = Field(..., ge=0)
    P90_MW: float = Field(..., ge=0)
    rho_ecmwf: float = Field(..., ge=-1, le=1)
    trust_score: float = Field(..., ge=0, le=1)
    coverage_flag: bool = True
    model_ver: str = "dee-v0.1"

    @field_validator("P90_MW")
    @classmethod
    def p90_geq_p50(cls, v: float, info: Any) -> float:  # type: ignore[name-defined]
        p50 = info.data.get("P50_MW", 0)
        if v < p50:
            raise ValueError(f"P90_MW ({v}) must be >= P50_MW ({p50})")
        return v

    @field_validator("P50_MW")
    @classmethod
    def p50_geq_p10(cls, v: float, info: Any) -> float:  # type: ignore[name-defined]
        p10 = info.data.get("P10_MW", 0)
        if v < p10:
            raise ValueError(f"P50_MW ({v}) must be >= P10_MW ({p10})")
        return v


# ---------------------------------------------------------------------------
# Execution types
# ---------------------------------------------------------------------------

class BidRecord(BaseModel):
    """A submitted market bid."""
    timestamp: datetime
    site_id: str
    horizon_h: int = Field(..., ge=0)
    bid_mw: float = Field(..., ge=0)
    optimal_quantile: float = Field(..., ge=0, le=1)
    expected_penalty_chf: float = Field(..., ge=0)
    trust_score: float = Field(..., ge=0, le=1)
    ramp_constrained: bool = False
    model_ver: str = "dee-v0.1"


class ImbalanceRecord(BaseModel):
    """Realised imbalance and penalty after settlement."""
    settlement_dt: datetime
    site_id: str
    bid_mw: float
    actual_mw: float
    imbalance_mw: float
    penalty_chf: float
    alpha_used: float   # which penalty rate applied (over or under)


# ---------------------------------------------------------------------------
# Pipeline run metadata
# ---------------------------------------------------------------------------

class PipelineRun(BaseModel):
    """Metadata for a single end-to-end DEE pipeline execution."""
    run_id: str
    run_time: datetime
    site_ids: list[str]
    models_available: list[str]
    models_missing: list[str] = []
    n_forecasts_produced: int = 0
    n_bids_submitted: int = 0
    n_rebalances: int = 0
    duration_s: Optional[float] = None
    status: str = "running"   # running | complete | failed
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Resolve forward reference
# ---------------------------------------------------------------------------

from typing import Any  # noqa: E402 — needed after Pydantic validators above
ForecastQuantiles.model_rebuild()


