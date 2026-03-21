"""
dee — Decorrelated Ensemble Engine
===================================
Algorithmic trading infrastructure for renewable energy markets.

Modules
-------
dee.ingestion   NWP data fetching, quality control, normalisation
dee.features    Feature engineering (residuals, ramp flags, atmospheric)
dee.models      Base models (XGBoost, LSTM, GP) + decorrelation stacker
dee.execution   Bid optimizer and intraday rebalancing agent
dee.output      Conformal intervals, trust scorer, forecast delivery
dee.utils       Shared helpers: config, logging, typed data models
"""

__version__ = "0.1.0"
