"""
dee.execution.rebalancing_agent
================================
Intraday Rebalancing Agent — continuously re-optimises open market positions
as fresh SCADA observations and updated NWP nowcasts arrive.

Architecture
------------
The agent runs as a scheduled loop (configurable cadence, default 15 min)
and decides for each open settlement period whether to revise the existing
bid by submitting a correction order to the intraday market.

Decision logic
--------------
A rebalancing order is triggered when ALL of the following hold:

  1. Forecast revision significance:
       |ΔP50| / σ_forecast > revision_threshold
     (the new P50 has moved by more than one forecast uncertainty unit)

  2. Intraday gate is still open:
       time_to_delivery > gate_closure_h

  3. Trust score of new forecast > trust_floor
     (do not act on a low-confidence update)

  4. Expected penalty reduction from rebalancing > transaction_cost_chf
     (don't trade if the cost of the correction exceeds the benefit)

Streaming data model
--------------------
The agent is designed to be driven by a message queue (e.g. MQTT or
Kafka topic) that publishes new DEE forecast records as they are produced.
In production this runs as an APScheduler job or a standalone async service.
The stateless design (all state passed in, nothing stored in the class)
makes testing straightforward and enables horizontal scaling.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
import pandas as pd

from dee.execution.bid_optimizer import MarketConfig, ProbabilisticBidOptimizer

log = logging.getLogger("dee.execution.rebalancing")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class RebalancingConfig:
    """
    Parameters that govern whether and when to submit a correction order.

    Attributes
    ----------
    revision_threshold  : Minimum |ΔP50| / σ to trigger rebalancing
    trust_floor         : Minimum trust score to act on a new forecast
    transaction_cost_chf: Fixed cost per correction order (brokerage + slippage)
    max_corrections_per_period : Cap on corrections per settlement period
    gate_closure_h      : Hours before delivery when intraday market closes
    cadence_min         : How often the agent polls for new forecasts
    """
    revision_threshold: float = 1.0
    trust_floor: float = 0.55
    transaction_cost_chf: float = 50.0
    max_corrections_per_period: int = 3
    gate_closure_h: float = 1.0
    cadence_min: int = 15


# ---------------------------------------------------------------------------
# State tracker for a single open settlement period
# ---------------------------------------------------------------------------

@dataclass
class PositionState:
    """Tracks the current bid and correction history for one settlement period."""
    settlement_dt: datetime
    site_id: str
    current_bid_mw: float
    n_corrections: int = 0
    last_p50_mw: Optional[float] = None
    last_sigma_mw: Optional[float] = None


# ---------------------------------------------------------------------------
# Rebalancing decision
# ---------------------------------------------------------------------------

@dataclass
class RebalancingDecision:
    settlement_dt: str
    site_id: str
    action: str                    # "rebalance" | "hold" | "gate_closed" | "trust_too_low"
    old_bid_mw: float
    new_bid_mw: float
    delta_mw: float
    expected_saving_chf: float
    reason: str


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class IntradayRebalancingAgent:
    """
    Stateless rebalancing decision engine.

    All state is passed in at call time — the agent computes a decision
    and returns it without side effects.  Persistence of PositionState
    across calls is the responsibility of the caller (e.g. a Redis cache
    or an in-memory dict keyed by settlement_dt × site_id).

    Parameters
    ----------
    rebal_cfg   : Rebalancing trigger thresholds
    market_cfg  : Penalty rates (shared with bid optimizer)
    spot_price  : Current spot price (CHF/MWh)
    """

    def __init__(
        self,
        rebal_cfg: Optional[RebalancingConfig] = None,
        market_cfg: Optional[MarketConfig] = None,
        spot_price: float = 60.0,
    ) -> None:
        self.cfg = rebal_cfg or RebalancingConfig()
        self.optimizer = ProbabilisticBidOptimizer(
            market_cfg=market_cfg, spot_price=spot_price
        )

    # ------------------------------------------------------------------
    # Core decision
    # ------------------------------------------------------------------

    def evaluate(
        self,
        position: PositionState,
        new_p10: float,
        new_p50: float,
        new_p90: float,
        new_trust: float,
        now: Optional[datetime] = None,
    ) -> RebalancingDecision:
        """
        Evaluate whether to rebalance an open position given a new forecast.

        Parameters
        ----------
        position    : Current PositionState for this settlement period
        new_p10/50/90: Updated DEE conformal forecast quantiles (MW)
        new_trust   : Updated DEE trust score
        now         : Current wall-clock time (defaults to UTC now)

        Returns
        -------
        RebalancingDecision with action and supporting metrics
        """
        now = now or datetime.now(tz=timezone.utc)
        settlement_dt = position.settlement_dt
        if settlement_dt.tzinfo is None:
            settlement_dt = settlement_dt.replace(tzinfo=timezone.utc)

        time_to_delivery_h = (settlement_dt - now).total_seconds() / 3600.0

        def _hold(reason: str, action: str = "hold") -> RebalancingDecision:
            return RebalancingDecision(
                settlement_dt=settlement_dt.isoformat(),
                site_id=position.site_id,
                action=action,
                old_bid_mw=position.current_bid_mw,
                new_bid_mw=position.current_bid_mw,
                delta_mw=0.0,
                expected_saving_chf=0.0,
                reason=reason,
            )

        # Guard 1: gate closed
        if time_to_delivery_h <= self.cfg.gate_closure_h:
            return _hold(
                f"Gate closed — {time_to_delivery_h:.1f}h to delivery", "gate_closed"
            )

        # Guard 2: correction cap
        if position.n_corrections >= self.cfg.max_corrections_per_period:
            return _hold(
                f"Max corrections ({self.cfg.max_corrections_per_period}) reached", "hold"
            )

        # Guard 3: trust floor
        if new_trust < self.cfg.trust_floor:
            return _hold(
                f"Trust score {new_trust:.2f} below floor {self.cfg.trust_floor:.2f}",
                "trust_too_low",
            )

        # Guard 4: forecast revision significance
        sigma = max((new_p90 - new_p10) / (2 * 1.282), 1e-3)  # approx σ from P10/P90 spread
        delta_p50 = abs(new_p50 - (position.last_p50_mw or new_p50))
        revision_z = delta_p50 / sigma

        if revision_z < self.cfg.revision_threshold:
            return _hold(
                f"Revision z={revision_z:.2f} below threshold {self.cfg.revision_threshold:.2f}"
            )

        # Compute new optimal bid
        bid_result = self.optimizer.compute_bid(
            p10=new_p10, p50=new_p50, p90=new_p90, trust_score=new_trust,
            site_id=position.site_id,
        )
        new_bid = bid_result.bid_mw
        delta = new_bid - position.current_bid_mw

        # Guard 5: expected saving must exceed transaction cost
        old_exp_pen = self.optimizer._expected_penalty(
            new_p10, new_p50, new_p90, position.current_bid_mw
        )
        new_exp_pen = bid_result.expected_penalty_chf
        expected_saving = old_exp_pen - new_exp_pen - self.cfg.transaction_cost_chf

        if expected_saving <= 0:
            return _hold(
                f"Expected saving CHF {expected_saving:.0f} ≤ 0 after transaction cost"
            )

        log.info(
            "REBALANCE %s %s: %.2f → %.2f MW  Δ=%.2f  saving=CHF %.0f  z=%.2f  trust=%.2f",
            position.site_id, settlement_dt.strftime("%H:%M"),
            position.current_bid_mw, new_bid, delta, expected_saving, revision_z, new_trust,
        )

        return RebalancingDecision(
            settlement_dt=settlement_dt.isoformat(),
            site_id=position.site_id,
            action="rebalance",
            old_bid_mw=round(position.current_bid_mw, 3),
            new_bid_mw=round(new_bid, 3),
            delta_mw=round(delta, 3),
            expected_saving_chf=round(expected_saving, 2),
            reason=(
                f"ΔP50={delta_p50:.1f} MW  z={revision_z:.2f}  "
                f"trust={new_trust:.2f}  {time_to_delivery_h:.1f}h to delivery"
            ),
        )

    # ------------------------------------------------------------------
    # Batch evaluation over a forecast DataFrame
    # ------------------------------------------------------------------

    def evaluate_schedule(
        self,
        positions: dict[str, PositionState],
        forecast_df: pd.DataFrame,
        now: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """
        Evaluate rebalancing decisions for a set of open positions
        given a batch of new forecast records.

        Parameters
        ----------
        positions   : Dict keyed by "{site_id}_{settlement_dt.isoformat()}"
        forecast_df : New DEE forecast records (columns: timestamp, site_id,
                      P10_MW, P50_MW, P90_MW, trust_score)
        now         : Wall-clock time for gate-closure evaluation

        Returns
        -------
        DataFrame of RebalancingDecision records
        """
        decisions = []
        for _, row in forecast_df.iterrows():
            key = f"{row['site_id']}_{row['timestamp']}"
            pos = positions.get(key)
            if pos is None:
                log.debug("No open position for key %s — skipping", key)
                continue

            decision = self.evaluate(
                position=pos,
                new_p10=float(row["P10_MW"]),
                new_p50=float(row["P50_MW"]),
                new_p90=float(row["P90_MW"]),
                new_trust=float(row["trust_score"]),
                now=now,
            )
            decisions.append(decision.__dict__)

        return pd.DataFrame(decisions) if decisions else pd.DataFrame()

    # ------------------------------------------------------------------
    # State update helper
    # ------------------------------------------------------------------

    @staticmethod
    def apply_decision(
        position: PositionState,
        decision: RebalancingDecision,
        new_p50: float,
        new_p90: float,
        new_p10: float,
    ) -> PositionState:
        """
        Return an updated PositionState after applying a rebalancing decision.
        The caller should persist this updated state.
        """
        if decision.action == "rebalance":
            position.current_bid_mw = decision.new_bid_mw
            position.n_corrections += 1

        sigma = max((new_p90 - new_p10) / (2 * 1.282), 1e-3)
        position.last_p50_mw = new_p50
        position.last_sigma_mw = sigma
        return position

