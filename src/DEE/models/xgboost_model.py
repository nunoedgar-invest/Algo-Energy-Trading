"""
dee.models.xgboost_model
========================
XGBoost base model for the Decorrelated Ensemble Engine.

Learns the residual between actual wind power production and the ECMWF
NWP P50 proxy.  Structurally independent of the LSTM (tree-based, no
temporal recursion) — a deliberate design choice for decorrelation.

Training protocol
-----------------
- Rolling 2-year window, retrained weekly on new SCADA data
- 5-fold time-series cross-validation (no shuffle — respects temporal order)
- Hyperparameters tuned via Optuna on validation RMSE
- Saved as a versioned artefact in data/models/xgb/

Outputs
-------
  predictions   pd.Series of point forecasts (residual, MW)
  feature_importances  pd.Series (gain-based)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error

log = logging.getLogger("dee.models.xgb")

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    log.warning("xgboost not installed — XGBoostModel will raise on fit/predict")


# ---------------------------------------------------------------------------
# Hyperparameter defaults  (override via config or Optuna sweep)
# ---------------------------------------------------------------------------

DEFAULT_PARAMS: dict = {
    "objective":         "reg:squarederror",
    "max_depth":         6,
    "learning_rate":     0.05,
    "n_estimators":      500,
    "colsample_bytree":  0.8,
    "subsample":         0.8,
    "min_child_weight":  5,
    "reg_alpha":         0.1,      # L1
    "reg_lambda":        1.0,      # L2
    "tree_method":       "hist",   # fast histogram method
    "device":            "cpu",    # set "cuda" if GPU available
    "random_state":      42,
    "n_jobs":            -1,
    "verbosity":         0,
}


# ---------------------------------------------------------------------------
# Model class
# ---------------------------------------------------------------------------

class XGBoostResidualModel:
    """
    XGBoost model that learns P_actual − P_NWP_proxy residuals.

    Parameters
    ----------
    params      : XGBoost hyperparameters (merged with DEFAULT_PARAMS)
    n_cv_splits : Number of time-series CV splits for evaluation
    early_stopping_rounds : Stop training if validation metric doesn't improve
    model_dir   : Where to save / load artefacts
    """

    def __init__(
        self,
        params: Optional[dict] = None,
        n_cv_splits: int = 5,
        early_stopping_rounds: int = 50,
        model_dir: Path = Path("data/models/xgb"),
    ) -> None:
        if not XGB_AVAILABLE:
            raise ImportError("xgboost is required: pip install xgboost")

        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.n_cv_splits = n_cv_splits
        self.early_stopping_rounds = early_stopping_rounds
        self.model_dir = model_dir
        self._model: Optional[xgb.XGBRegressor] = None
        self._feature_cols: list[str] = []

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        eval_set: Optional[list[tuple[pd.DataFrame, pd.Series]]] = None,
    ) -> "XGBoostResidualModel":
        """
        Train on feature matrix X with target residuals y.

        Parameters
        ----------
        X         : Feature DataFrame (output of dee.features.engineering)
        y         : Target series — target_residual column
        eval_set  : Optional list of (X_val, y_val) tuples for early stopping
        """
        self._feature_cols = X.columns.tolist()
        log.info("Fitting XGBoost on %d samples, %d features", len(X), X.shape[1])

        self._model = xgb.XGBRegressor(**self.params)

        fit_kwargs: dict = {}
        if eval_set is not None:
            fit_kwargs["eval_set"] = eval_set
            fit_kwargs["verbose"] = False
            # early_stopping_rounds moved to constructor in XGB 2.x
            self._model.set_params(early_stopping_rounds=self.early_stopping_rounds)

        self._model.fit(X, y, **fit_kwargs)
        log.info("XGBoost training complete. Best iteration: %s",
                 getattr(self._model, "best_iteration", "N/A"))
        return self

    def cross_validate(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> pd.DataFrame:
        """
        Time-series cross-validation with n_cv_splits folds.

        Returns a DataFrame with fold-level RMSE and MAE — used to track
        whether residual-learning improves on the NWP baseline.
        """
        tscv = TimeSeriesSplit(n_splits=self.n_cv_splits)
        results = []

        for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
            X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

            model = xgb.XGBRegressor(**self.params)
            model.fit(X_tr, y_tr, verbose=False)
            preds = model.predict(X_val)

            rmse = float(np.sqrt(mean_squared_error(y_val, preds)))
            mae  = float(np.mean(np.abs(y_val - preds)))

            # NWP baseline: predicting zero residual (i.e. trust ECMWF blindly)
            baseline_rmse = float(np.sqrt(mean_squared_error(y_val, np.zeros_like(preds))))

            results.append({
                "fold":          fold,
                "n_train":       len(X_tr),
                "n_val":         len(X_val),
                "rmse":          rmse,
                "mae":           mae,
                "baseline_rmse": baseline_rmse,
                "rmse_reduction_pct": 100 * (baseline_rmse - rmse) / baseline_rmse,
            })
            log.info("Fold %d  RMSE=%.3f  baseline=%.3f  reduction=%.1f%%",
                     fold, rmse, baseline_rmse, results[-1]["rmse_reduction_pct"])

        return pd.DataFrame(results)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return residual predictions (MW)."""
        self._assert_fitted()
        return self._model.predict(X[self._feature_cols])  # type: ignore[union-attr]

    def predict_with_correction(
        self,
        X: pd.DataFrame,
        ecmwf_proxy: pd.Series,
    ) -> pd.Series:
        """
        Return corrected power forecast:  ŷ = P_ECMWF_proxy + residual_prediction
        Clipped to [0, ∞) — power cannot be negative.
        """
        residual = self.predict(X)
        corrected = ecmwf_proxy.values + residual
        return pd.Series(np.clip(corrected, 0, None), index=X.index, name="xgb_power_mw")

    # ------------------------------------------------------------------
    # Feature importance
    # ------------------------------------------------------------------

    @property
    def feature_importances(self) -> pd.Series:
        """Gain-based feature importance, sorted descending."""
        self._assert_fitted()
        scores = self._model.get_booster().get_score(importance_type="gain")  # type: ignore
        return (
            pd.Series(scores, name="importance")
            .reindex(self._feature_cols, fill_value=0)
            .sort_values(ascending=False)
        )

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, run_tag: str = "latest") -> Path:
        """Save model to model_dir / xgb_{run_tag}.json"""
        self._assert_fitted()
        self.model_dir.mkdir(parents=True, exist_ok=True)
        path = self.model_dir / f"xgb_{run_tag}.json"
        self._model.save_model(str(path))  # type: ignore[union-attr]
        log.info("XGBoost model saved → %s", path)
        return path

    def load(self, run_tag: str = "latest") -> "XGBoostResidualModel":
        """Load model from model_dir / xgb_{run_tag}.json"""
        path = self.model_dir / f"xgb_{run_tag}.json"
        if not path.exists():
            raise FileNotFoundError(f"No saved model at {path}")
        self._model = xgb.XGBRegressor(**self.params)
        self._model.load_model(str(path))
        log.info("XGBoost model loaded ← %s", path)
        return self

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _assert_fitted(self) -> None:
        if self._model is None:
            raise RuntimeError("Model is not fitted. Call .fit() first.")

