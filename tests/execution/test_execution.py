"""
Unit tests for dee.execution.bid_optimizer and dee.execution.rebalancing_agent
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from dee.execution.bid_optimizer import BidResult, MarketConfig, ProbabilisticBidOptimizer
from dee.execution.rebalancing_agent import (
    IntradayRebalancingAgent,
    PositionState,
    RebalancingConfig,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def default_optimizer() -> ProbabilisticBidOptimizer:
    cfg = MarketConfig(alpha_over=10.0, alpha_under=80.0, max_bid_mw=100.0)
    return ProbabilisticBidOptimizer(market_cfg=cfg, spot_price=60.0)


@pytest.fixture
def forecast_row() -> dict:
    return dict(
        timestamp="2025-04-01T12:00:00+00:00",
        site_id="WF_CH_001",
        horizon_h=6,
        P10_MW=10.0,
        P50_MW=22.0,
        P90_MW=35.0,
        trust_score=0.80,
    )


@pytest.fixture
def forecast_df(forecast_row) -> pd.DataFrame:
    rows = []
    for i in range(4):
        r = forecast_row.copy()
        r["timestamp"] = f"2025-04-01T{12+i*2:02d}:00:00+00:00"
        rows.append(r)
    return pd.DataFrame(rows)


@pytest.fixture
def actuals_df(forecast_df) -> pd.DataFrame:
    return pd.DataFrame({
        "timestamp": forecast_df["timestamp"],
        "site_id":   forecast_df["site_id"],
        "actual_mw": np.full(len(forecast_df), 20.0),
    })


@pytest.fixture
def default_agent() -> IntradayRebalancingAgent:
    cfg = RebalancingConfig(
        revision_threshold=1.0,
        trust_floor=0.55,
        transaction_cost_chf=50.0,
        max_corrections_per_period=3,
        gate_closure_h=1.0,
    )
    return IntradayRebalancingAgent(rebal_cfg=cfg)


@pytest.fixture
def open_position() -> PositionState:
    return PositionState(
        settlement_dt=datetime(2025, 4, 1, 14, 0, 0, tzinfo=timezone.utc),
        site_id="WF_CH_001",
        current_bid_mw=20.0,
        n_corrections=0,
        last_p50_mw=20.0,
        last_sigma_mw=5.0,
    )


# ---------------------------------------------------------------------------
# ProbabilisticBidOptimizer — optimal quantile
# ---------------------------------------------------------------------------

class TestOptimalQuantile:
    def test_default_asymmetry(self, default_optimizer):
        # alpha_under=80, alpha_over=10 → 80/(80+10) ≈ 0.889
        q = default_optimizer.optimal_quantile
        assert q == pytest.approx(80 / 90, rel=1e-4)

    def test_symmetric_penalties_give_p50(self):
        cfg = MarketConfig(alpha_over=50.0, alpha_under=50.0)
        opt = ProbabilisticBidOptimizer(market_cfg=cfg)
        assert opt.optimal_quantile == pytest.approx(0.50)

    def test_severe_undercost_gives_high_quantile(self):
        cfg = MarketConfig(alpha_over=5.0, alpha_under=95.0)
        opt = ProbabilisticBidOptimizer(market_cfg=cfg)
        assert opt.optimal_quantile > 0.90


# ---------------------------------------------------------------------------
# ProbabilisticBidOptimizer — compute_bid
# ---------------------------------------------------------------------------

class TestComputeBid:
    def test_returns_bid_result(self, default_optimizer, forecast_row):
        result = default_optimizer.compute_bid(
            p10=forecast_row["P10_MW"],
            p50=forecast_row["P50_MW"],
            p90=forecast_row["P90_MW"],
            trust_score=forecast_row["trust_score"],
        )
        assert isinstance(result, BidResult)

    def test_bid_between_p10_and_p90(self, default_optimizer):
        result = default_optimizer.compute_bid(p10=10.0, p50=22.0, p90=35.0, trust_score=0.9)
        assert 10.0 <= result.bid_mw <= 35.0

    def test_low_trust_reverts_to_p50_quantile(self, default_optimizer):
        result = default_optimizer.compute_bid(p10=10.0, p50=22.0, p90=35.0, trust_score=0.30)
        assert result.optimal_quantile == pytest.approx(0.50)

    def test_bid_capped_at_max_bid_mw(self):
        cfg = MarketConfig(alpha_under=99.0, alpha_over=1.0, max_bid_mw=15.0)
        opt = ProbabilisticBidOptimizer(market_cfg=cfg)
        result = opt.compute_bid(p10=10.0, p50=22.0, p90=35.0, trust_score=0.9)
        assert result.bid_mw <= 15.0

    def test_bid_non_negative(self, default_optimizer):
        result = default_optimizer.compute_bid(p10=0.0, p50=0.5, p90=2.0, trust_score=0.9)
        assert result.bid_mw >= 0.0

    def test_expected_penalty_non_negative(self, default_optimizer):
        result = default_optimizer.compute_bid(p10=10.0, p50=22.0, p90=35.0, trust_score=0.8)
        assert result.expected_penalty_chf >= 0.0


# ---------------------------------------------------------------------------
# ProbabilisticBidOptimizer — bid schedule
# ---------------------------------------------------------------------------

class TestComputeBidSchedule:
    def test_returns_dataframe(self, default_optimizer, forecast_df):
        result = default_optimizer.compute_bid_schedule(forecast_df)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(forecast_df)

    def test_ramp_constrained_flag_present(self, default_optimizer, forecast_df):
        result = default_optimizer.compute_bid_schedule(forecast_df)
        assert "ramp_constrained" in result.columns

    def test_ramp_constraint_enforced(self):
        cfg = MarketConfig(
            alpha_under=80.0, alpha_over=10.0,
            max_bid_mw=100.0,
            ramp_limit_mw_h=1.0,       # very tight ramp limit
            settlement_period_min=15,
        )
        opt = ProbabilisticBidOptimizer(market_cfg=cfg)
        # Wide P10/P90 spread → high bid; tight ramp means consecutive bids should not jump
        df = pd.DataFrame([{
            "timestamp": f"2025-04-01T{h:02d}:00:00+00:00",
            "site_id": "WF_CH_001",
            "horizon_h": h,
            "P10_MW": 0.0,
            "P50_MW": 50.0,
            "P90_MW": 100.0,
            "trust_score": 0.9,
        } for h in range(6, 10)])
        result = opt.compute_bid_schedule(df)
        bids = result["bid_mw"].values
        dt_h = cfg.settlement_period_min / 60.0
        for i in range(1, len(bids)):
            assert abs(bids[i] - bids[i - 1]) <= cfg.ramp_limit_mw_h * dt_h + 1e-6

    def test_missing_columns_raises(self, default_optimizer):
        bad_df = pd.DataFrame({"timestamp": ["2025-04-01T12:00:00Z"], "P50_MW": [20.0]})
        with pytest.raises(ValueError, match="Missing columns"):
            default_optimizer.compute_bid_schedule(bad_df)


# ---------------------------------------------------------------------------
# ProbabilisticBidOptimizer — backtest
# ---------------------------------------------------------------------------

class TestBacktest:
    def test_returns_dataframe_with_penalty(self, default_optimizer, forecast_df, actuals_df):
        result = default_optimizer.backtest(forecast_df, actuals_df)
        assert "realised_penalty_chf" in result.columns
        assert (result["realised_penalty_chf"] >= 0).all()

    def test_attrs_populated(self, default_optimizer, forecast_df, actuals_df):
        result = default_optimizer.backtest(forecast_df, actuals_df)
        assert "total_penalty_chf" in result.attrs
        assert "penalty_reduction_pct" in result.attrs


# ---------------------------------------------------------------------------
# IntradayRebalancingAgent — evaluate
# ---------------------------------------------------------------------------

class TestRebalancingAgent:
    def _now_with_margin(self, settlement_dt: datetime, h_before: float = 3.0) -> datetime:
        return settlement_dt - timedelta(hours=h_before)

    def test_rebalances_on_large_revision(self, default_agent, open_position):
        now = self._now_with_margin(open_position.settlement_dt)
        # New P50 is 10 MW above old last_p50 — large revision
        decision = default_agent.evaluate(
            position=open_position,
            new_p10=15.0, new_p50=32.0, new_p90=45.0,
            new_trust=0.80,
            now=now,
        )
        assert decision.action == "rebalance"

    def test_holds_when_gate_closed(self, default_agent, open_position):
        # now is only 0.5h before delivery — gate is closed
        now = open_position.settlement_dt - timedelta(minutes=30)
        decision = default_agent.evaluate(
            position=open_position,
            new_p10=15.0, new_p50=32.0, new_p90=45.0,
            new_trust=0.80,
            now=now,
        )
        assert decision.action == "gate_closed"

    def test_holds_on_low_trust(self, default_agent, open_position):
        now = self._now_with_margin(open_position.settlement_dt)
        decision = default_agent.evaluate(
            position=open_position,
            new_p10=15.0, new_p50=32.0, new_p90=45.0,
            new_trust=0.30,    # below trust_floor=0.55
            now=now,
        )
        assert decision.action == "trust_too_low"

    def test_holds_on_small_revision(self, default_agent, open_position):
        now = self._now_with_margin(open_position.settlement_dt)
        decision = default_agent.evaluate(
            position=open_position,
            new_p10=19.0, new_p50=20.5, new_p90=22.0,  # tiny revision from last_p50=20
            new_trust=0.85,
            now=now,
        )
        assert decision.action == "hold"

    def test_holds_when_max_corrections_reached(self, default_agent, open_position):
        open_position.n_corrections = 3   # at the cap
        now = self._now_with_margin(open_position.settlement_dt)
        decision = default_agent.evaluate(
            position=open_position,
            new_p10=10.0, new_p50=40.0, new_p90=50.0,
            new_trust=0.90,
            now=now,
        )
        assert decision.action == "hold"

    def test_delta_mw_is_zero_on_hold(self, default_agent, open_position):
        now = self._now_with_margin(open_position.settlement_dt)
        decision = default_agent.evaluate(
            position=open_position,
            new_p10=19.5, new_p50=20.2, new_p90=21.0,
            new_trust=0.85,
            now=now,
        )
        assert decision.delta_mw == 0.0

    def test_apply_decision_increments_corrections(self, default_agent, open_position):
        now = self._now_with_margin(open_position.settlement_dt)
        decision = default_agent.evaluate(
            position=open_position,
            new_p10=15.0, new_p50=35.0, new_p90=45.0,
            new_trust=0.85,
            now=now,
        )
        if decision.action == "rebalance":
            updated = default_agent.apply_decision(
                open_position, decision,
                new_p50=35.0, new_p90=45.0, new_p10=15.0,
            )
            assert updated.n_corrections == 1
            assert updated.current_bid_mw == decision.new_bid_mw


