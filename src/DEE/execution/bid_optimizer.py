"""
dee.execution.bid_optimizer
============================
Probabilistic Bid Optimizer — translates DEE forecast distributions into
optimal market bids for day-ahead (DA) and intraday (ID) electricity markets.

Problem
-------
A wind energy trader must submit a production bid Q (MWh) for each settlement
period.  If actual production P deviates from Q, imbalance penalties apply:

    Penalty = max(α_over  · (Q − P),  0)   # over-delivery (spill)
            + max(α_under · (P − Q),  0)   # under-delivery (shortage)

where α_over and α_under are asymmetric penalty rates set by the TSO.
Under the Swiss / European market structure, α_under >> α_over because
grid shortfall is more costly than surplus.

Solution
--------
Given a forecast distribution [P10, P50, P90] (and optionally full quantiles),
we solve:

    Q* = argmin_Q  E[penalty(Q, P)]
       = argmin_Q  α_over · E[max(Q-P, 0)] + α_under · E[max(P-Q, 0)]

The closed-form solution under a continuous forecast CDF F is:

    Q* = F⁻¹( α_under / (α_over + α_under) )

i.e. the (α_under / (α_over + α_under))-quantile of the forecast distribution.

We approximate F⁻¹ from the conformal P10/P50/P90 using quantile interpolation,
then apply portfolio-level constraints (ramp limits, grid connection cap).

References
----------
Zugno et al. (2013) "A bilevel model for electricity retailers' participation
in a demand response market environment." Energy Economics.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.optimize import minimize_scalar

log = logging.getLogger("dee.execution.bid_optimizer")


# ---------------------------------------------------------------------------
# Market and penalty configuration
# ---------------------------------------------------------------------------

@dataclass
class MarketConfig:
    """
    Penalty and market structure configuration.

    Attributes
    ----------
    alpha_over      : Penalty rate for over-delivery (CHF/MWh above bid)
    alpha_under     : Penalty rate for under-delivery (CHF/MWh below bid)
    gate_closure_h  : Hours before delivery when bids are locked
    min_bid_mw      : Minimum bid quantity (often 0)
    max_bid_mw      : Grid connection capacity cap (MW)
    ramp_limit_mw_h : Maximum allowed bid change between adjacent periods (MW/h)
    settlement_period_min : Length of imbalance settlement period (minutes)
    """
    alpha_over: float = 10.0             # CHF/MWh — spill (mild)
    alpha_under: float = 80.0            # CHF/MWh — shortage (severe)
    gate_closure_h: float = 1.0          # intraday gate: 1h before delivery
    min_bid_mw: float = 0.0
    max_bid_mw: float = 500.0            # override per site
    ramp_limit_mw_h: float = 50.0        # 50 MW ramp per hour
    settlement_period_min: int = 15      # 15-min or 30-min depending on market


@dataclass
class BidResult:
    """Single optimised bid."""
    timestamp: str
    site_id: str
    horizon_h: int
    bid_mw: float                        # optimal bid quantity
    expected_penalty_chf: float         # E[penalty] at optimal bid
    penalty_pct_revenue: float          # as % of P50 × spot_price
    optimal_quantile: float             # the solved quantile level
    trust_score: float
    P10_MW: float
    P50_MW: float
    P90_MW: float


# ---------------------------------------------------------------------------
# Core optimizer
# ---------------------------------------------------------------------------

class ProbabilisticBidOptimizer:
    """
    Translates DEE forecast distributions into optimal market bids.

    Parameters
    ----------
    market_cfg  : Penalty rates and market structure
    spot_price  : Current spot price (CHF/MWh) — used for penalty normalisation
    """

    def __init__(
        self,
        market_cfg: Optional[MarketConfig] = None,
        spot_price: float = 60.0,
    ) -> None:
        self.market_cfg = market_cfg or MarketConfig()
        self.spot_price = spot_price

    # ------------------------------------------------------------------
    # Optimal quantile (closed form)
    # ------------------------------------------------------------------

    @property
    def optimal_quantile(self) -> float:
        """
        The optimal bid quantile under asymmetric linear penalties.

        Q* = F⁻¹( α_under / (α_over + α_under) )

        Under the default α_under=80, α_over=10 this resolves to the
        88.9th percentile — the optimizer deliberately bids high to avoid
        the more costly under-delivery penalty.
        """
        cfg = self.market_cfg
        return cfg.alpha_under / (cfg.alpha_over + cfg.alpha_under)

    # ------------------------------------------------------------------
    # Single-period bid
    # ------------------------------------------------------------------

    def compute_bid(
        self,
        p10: float,
        p50: float,
        p90: float,
        trust_score: float = 1.0,
        timestamp: str = "",
        site_id: str = "",
        horizon_h: int = 0,
    ) -> BidResult:
        """
        Compute the optimal bid for a single forecast record.

        When trust_score < 0.5, fall back to the P50 bid (conservative default).

        Parameters
        ----------
        p10, p50, p90 : Conformal forecast quantiles (MW)
        trust_score   : DEE trust score (0–1) — low trust → revert to P50
        """
        if trust_score < 0.5:
            # Low trust: revert to naive P50 bid
            bid_q = 0.50
            log.warning("Low trust score (%.2f) for %s h%d — reverting to P50 bid",
                        trust_score, site_id, horizon_h)
        else:
            bid_q = self.optimal_quantile

        bid_mw = self._quantile_from_triangle(p10, p50, p90, bid_q)
        bid_mw = float(np.clip(bid_mw, self.market_cfg.min_bid_mw, self.market_cfg.max_bid_mw))

        # Expected penalty at optimal bid (analytical under triangular approx)
        exp_penalty = self._expected_penalty(p10, p50, p90, bid_mw)
        rev_ref = p50 * self.spot_price if p50 > 0 else 1.0
        pen_pct = 100 * exp_penalty / rev_ref

        return BidResult(
            timestamp=timestamp,
            site_id=site_id,
            horizon_h=horizon_h,
            bid_mw=round(bid_mw, 3),
            expected_penalty_chf=round(exp_penalty, 2),
            penalty_pct_revenue=round(pen_pct, 3),
            optimal_quantile=round(bid_q, 4),
            trust_score=round(trust_score, 4),
            P10_MW=round(p10, 3),
            P50_MW=round(p50, 3),
            P90_MW=round(p90, 3),
        )

    # ------------------------------------------------------------------
    # Portfolio of bids (with ramp constraints)
    # ------------------------------------------------------------------

    def compute_bid_schedule(
        self,
        forecast_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Compute a full bid schedule for a sequence of forecast periods,
        enforcing ramp-rate constraints between adjacent periods.

        Parameters
        ----------
        forecast_df : DataFrame with columns:
                      timestamp, site_id, horizon_h,
                      P10_MW, P50_MW, P90_MW, trust_score

        Returns
        -------
        DataFrame with all BidResult fields plus a ramp_constrained flag.
        """
        required = ["timestamp", "site_id", "horizon_h", "P10_MW", "P50_MW", "P90_MW", "trust_score"]
        _check_columns(forecast_df, required)

        results = []
        prev_bid: Optional[float] = None

        for _, row in forecast_df.iterrows():
            result = self.compute_bid(
                p10=row["P10_MW"], p50=row["P50_MW"], p90=row["P90_MW"],
                trust_score=row["trust_score"],
                timestamp=str(row["timestamp"]),
                site_id=str(row["site_id"]),
                horizon_h=int(row["horizon_h"]),
            )

            # Apply ramp constraint
            ramp_constrained = False
            if prev_bid is not None:
                dt_h = self.market_cfg.settlement_period_min / 60.0
                max_delta = self.market_cfg.ramp_limit_mw_h * dt_h
                delta = result.bid_mw - prev_bid
                if abs(delta) > max_delta:
                    result.bid_mw = round(prev_bid + np.sign(delta) * max_delta, 3)
                    ramp_constrained = True
                    log.debug("Ramp constraint applied: %.2f → %.2f MW", prev_bid, result.bid_mw)

            prev_bid = result.bid_mw
            d = result.__dict__.copy()
            d["ramp_constrained"] = ramp_constrained
            results.append(d)

        return pd.DataFrame(results)

    # ------------------------------------------------------------------
    # Backtesting
    # ------------------------------------------------------------------

    def backtest(
        self,
        forecast_df: pd.DataFrame,
        actuals_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Evaluate bid schedule against realised production.

        Parameters
        ----------
        forecast_df : Output of compute_bid_schedule
        actuals_df  : DataFrame with columns: timestamp, site_id, actual_mw

        Returns
        -------
        DataFrame with realised penalty, imbalance, and P&L contribution.
        """
        bids = self.compute_bid_schedule(forecast_df)
        merged = bids.merge(
            actuals_df[["timestamp", "site_id", "actual_mw"]],
            on=["timestamp", "site_id"],
            how="left",
        )

        cfg = self.market_cfg
        imbalance = merged["actual_mw"] - merged["bid_mw"]
        merged["imbalance_mw"] = imbalance
        merged["realised_penalty_chf"] = (
            np.where(imbalance < 0, cfg.alpha_under * imbalance.abs(),   # under-delivery
                     cfg.alpha_over  * imbalance.abs())                   # over-delivery
        )
        merged["penalty_pct_p50_rev"] = (
            100 * merged["realised_penalty_chf"]
            / (merged["P50_MW"] * self.spot_price).clip(lower=1)
        )

        total_pen = merged["realised_penalty_chf"].sum()
        baseline_pen = self._p50_baseline_penalty(merged, cfg)
        reduction = 100 * (baseline_pen - total_pen) / max(baseline_pen, 1)

        log.info(
            "Backtest: n=%d  total_penalty=CHF %.0f  baseline=CHF %.0f  "
            "reduction=%.1f%%",
            len(merged), total_pen, baseline_pen, reduction,
        )
        merged.attrs["total_penalty_chf"] = total_pen
        merged.attrs["baseline_penalty_chf"] = baseline_pen
        merged.attrs["penalty_reduction_pct"] = reduction
        return merged

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _quantile_from_triangle(
        p10: float, p50: float, p90: float, q: float
    ) -> float:
        """
        Approximate the q-th quantile by piecewise-linear interpolation
        through the three known quantile points (P10, P50, P90).
        """
        quantiles = np.array([0.10, 0.50, 0.90])
        values    = np.array([p10,  p50,  p90])
        # Clip duplicates that can arise when uncertainty is very low
        if np.all(np.diff(values) == 0):
            return float(p50)
        # Ensure monotonicity
        values = np.maximum.accumulate(values)
        interp = interp1d(quantiles, values, kind="linear",
                          bounds_error=False, fill_value=(p10, p90))
        return float(interp(q))

    def _expected_penalty(
        self, p10: float, p50: float, p90: float, bid: float
    ) -> float:
        """
        Approximate E[penalty] by Monte Carlo sampling from the triangular
        interpolation of the forecast distribution.
        """
        rng = np.random.default_rng(42)
        samples = np.array([
            self._quantile_from_triangle(p10, p50, p90, q)
            for q in rng.uniform(0.05, 0.95, 500)
        ])
        cfg = self.market_cfg
        imbalance = samples - bid
        penalty = np.where(imbalance < 0, cfg.alpha_under * np.abs(imbalance),
                           cfg.alpha_over * np.abs(imbalance))
        return float(penalty.mean())

    @staticmethod
    def _p50_baseline_penalty(df: pd.DataFrame, cfg: MarketConfig) -> float:
        """Penalty that would have been incurred by always bidding P50."""
        imbalance = df["actual_mw"] - df["P50_MW"]
        return float(np.where(imbalance < 0, cfg.alpha_under * imbalance.abs(),
                               cfg.alpha_over * imbalance.abs()).sum())


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _check_columns(df: pd.DataFrame, required: list[str]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in forecast DataFrame: {missing}")



