"""
dee.models.stacker
==================
Decorrelation stacker — the core innovation of the DEE.

Combines XGBoost, LSTM, and GP base model predictions into a single
ensemble forecast, subject to a hard constraint on correlation with
the ECMWF NWP baseline.

Objective
---------
    min_w  ‖y − w·Ŷ_base‖²  +  λ · ρ(w·Ŷ_base, ŷ_ECMWF)

    subject to:
        ρ(ŷ_stack, ŷ_ECMWF) ≤ ρ_target    (decorrelation constraint)
        Σ w_i = 1                           (convex combination)
        w_i ≥ 0                             (non-negative weights)

Solved via scipy.optimize.minimize (SLSQP) with Lagrange multiplier search
over λ until the ρ constraint is satisfied.

Outputs
-------
    ŷ_stack   np.ndarray — stacked power forecast (MW, corrected)
    weights   dict        — final blending weights per base model
    rho_ecmwf float       — realised ρ(ŷ_stack, ŷ_ECMWF) on validation set
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize, OptimizeResult

log = logging.getLogger("dee.models.stacker")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class StackerConfig:
    rho_target: float = 0.50           # maximum allowed ρ with ECMWF
    lambda_init: float = 0.1           # initial Lagrange multiplier
    lambda_max: float = 100.0          # upper bound for λ search
    lambda_n_steps: int = 30           # number of λ values to try
    weight_lower_bound: float = 0.0    # minimum weight per model
    rho_alert_threshold: float = 0.70  # live monitoring alert level
    model_dir: Path = Path("data/models/stacker")


@dataclass
class StackerResult:
    weights: dict[str, float]
    rho_ecmwf: float
    rmse: float
    lambda_used: float
    constraint_satisfied: bool
    predictions: np.ndarray


# ---------------------------------------------------------------------------
# Core stacker
# ---------------------------------------------------------------------------

class DecorrelationStacker:
    """
    Meta-learner that blends base model predictions under a correlation constraint.

    Parameters
    ----------
    config  : StackerConfig with tuning parameters
    """

    def __init__(self, config: Optional[StackerConfig] = None) -> None:
        self.config = config or StackerConfig()
        self._weights: Optional[np.ndarray] = None
        self._model_names: list[str] = []

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(
        self,
        base_preds: pd.DataFrame,
        y_actual: pd.Series,
        ecmwf_proxy: pd.Series,
    ) -> StackerResult:
        """
        Fit stacking weights on a held-out validation set.

        Parameters
        ----------
        base_preds  : DataFrame with columns [xgb_pred, lstm_pred, gp_mean, gp_std]
                      (one row per sample, aligned with y_actual)
        y_actual    : Actual wind power production (MW)
        ecmwf_proxy : ECMWF NWP P50 proxy (MW) — the baseline we decorrelate from

        Returns
        -------
        StackerResult with optimal weights and evaluation metrics
        """
        self._model_names = [c for c in base_preds.columns if not c.endswith("_std")]
        P = base_preds[self._model_names].values.astype(float)
        y = y_actual.values.astype(float)
        ref = ecmwf_proxy.values.astype(float)

        log.info("Fitting decorrelation stacker: %d samples, models=%s",
                 len(y), self._model_names)
        log.info("ρ target: %.2f  λ search: [%.3f, %.1f] in %d steps",
                 self.config.rho_target, self.config.lambda_init,
                 self.config.lambda_max, self.config.lambda_n_steps)

        best: Optional[StackerResult] = None

        lambdas = np.logspace(
            np.log10(self.config.lambda_init),
            np.log10(self.config.lambda_max),
            self.config.lambda_n_steps,
        )

        for lam in lambdas:
            result = self._solve_slsqp(P, y, ref, lam)
            if best is None or result.rmse < best.rmse:
                best = result
            if result.constraint_satisfied:
                log.info("Constraint satisfied at λ=%.4f  ρ=%.3f  RMSE=%.3f",
                         lam, result.rho_ecmwf, result.rmse)
                break
        else:
            log.warning(
                "ρ constraint (≤%.2f) NOT satisfied after λ search. "
                "Best ρ=%.3f at λ=%.2f. Consider relaxing ρ_target or "
                "adding more structurally independent base models.",
                self.config.rho_target,
                best.rho_ecmwf if best else float("nan"),
                self.config.lambda_max,
            )

        self._weights = np.array(list(best.weights.values()))  # type: ignore[union-attr]
        log.info("Final weights: %s", best.weights)  # type: ignore[union-attr]
        return best  # type: ignore[return-value]

    def _solve_slsqp(
        self,
        P: np.ndarray,
        y: np.ndarray,
        ref: np.ndarray,
        lam: float,
    ) -> StackerResult:
        """
        Single SLSQP solve for given λ.

        Objective:  ‖y − P·w‖² + λ · ρ(P·w, ref)
        Constraints: Σw=1, w≥0
        """
        n_models = P.shape[1]
        w0 = np.ones(n_models) / n_models  # equal-weight initialisation

        def objective(w: np.ndarray) -> float:
            ŷ = P @ w
            rmse_term = float(np.mean((y - ŷ) ** 2))
            rho_term = float(_pearson_r(ŷ, ref))
            return rmse_term + lam * rho_term

        def grad(w: np.ndarray) -> np.ndarray:
            ŷ = P @ w
            d_rmse = -2 / len(y) * P.T @ (y - ŷ)
            d_rho  = lam * _pearson_r_grad(P, ŷ, ref)
            return d_rmse + d_rho

        constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
        bounds = [(self.config.weight_lower_bound, 1.0)] * n_models

        res: OptimizeResult = minimize(
            objective, w0, jac=grad,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-9, "maxiter": 500},
        )

        if not res.success:
            log.debug("SLSQP did not converge at λ=%.4f: %s", lam, res.message)

        w_opt = np.clip(res.x, 0, 1)
        w_opt /= w_opt.sum()   # re-normalise after clipping

        ŷ_stack = P @ w_opt
        rho = float(_pearson_r(ŷ_stack, ref))
        rmse = float(np.sqrt(np.mean((y - ŷ_stack) ** 2)))

        return StackerResult(
            weights={name: float(w) for name, w in zip(self._model_names, w_opt)},
            rho_ecmwf=rho,
            rmse=rmse,
            lambda_used=lam,
            constraint_satisfied=rho <= self.config.rho_target,
            predictions=ŷ_stack,
        )

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, base_preds: pd.DataFrame) -> np.ndarray:
        """Blend base model predictions using fitted weights."""
        if self._weights is None:
            raise RuntimeError("Stacker not fitted. Call .fit() first.")
        P = base_preds[self._model_names].values.astype(float)
        return (P @ self._weights).clip(min=0)  # power cannot be negative

    # ------------------------------------------------------------------
    # Live correlation monitor
    # ------------------------------------------------------------------

    def monitor_rho(
        self,
        ŷ_stack: pd.Series,
        ŷ_ecmwf: pd.Series,
        window: int = 36,            # 36 × 10-min = 6 hours
    ) -> pd.Series:
        """
        Rolling Pearson ρ between stacked forecast and ECMWF.
        Values exceeding rho_alert_threshold should trigger a trust score downgrade.
        """
        return (
            ŷ_stack.rolling(window, min_periods=max(5, window // 4))
            .corr(ŷ_ecmwf)
            .rename("rho_ecmwf_rolling")
        )

    def alert(self, rho_rolling: pd.Series) -> pd.Series:
        """Boolean series — True where ρ exceeds the alert threshold."""
        return rho_rolling > self.config.rho_alert_threshold

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, run_tag: str = "latest") -> Path:
        if self._weights is None:
            raise RuntimeError("Nothing to save — stacker not fitted.")
        import json
        self.config.model_dir.mkdir(parents=True, exist_ok=True)
        path = self.config.model_dir / f"stacker_{run_tag}.json"
        payload = {
            "weights": dict(zip(self._model_names, self._weights.tolist())),
            "model_names": self._model_names,
            "config": {
                "rho_target":          self.config.rho_target,
                "rho_alert_threshold": self.config.rho_alert_threshold,
            },
        }
        path.write_text(json.dumps(payload, indent=2))
        log.info("Stacker saved → %s", path)
        return path

    def load(self, run_tag: str = "latest") -> "DecorrelationStacker":
        import json
        path = self.config.model_dir / f"stacker_{run_tag}.json"
        if not path.exists():
            raise FileNotFoundError(f"No saved stacker at {path}")
        payload = json.loads(path.read_text())
        self._model_names = payload["model_names"]
        self._weights = np.array(list(payload["weights"].values()))
        log.info("Stacker loaded ← %s  weights=%s", path, payload["weights"])
        return self


# ---------------------------------------------------------------------------
# Correlation helpers
# ---------------------------------------------------------------------------

def _pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation coefficient — returns 0 if std is zero."""
    a_c = a - a.mean()
    b_c = b - b.mean()
    denom = np.std(a) * np.std(b) * len(a)
    if denom < 1e-10:
        return 0.0
    return float(np.dot(a_c, b_c) / denom)


def _pearson_r_grad(P: np.ndarray, ŷ: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """
    Gradient of ρ(P·w, ref) with respect to w.
    Used to provide analytical gradients to SLSQP.
    """
    n = len(ref)
    ŷ_c = ŷ - ŷ.mean()
    r_c = ref - ref.mean()
    std_ŷ = np.std(ŷ) + 1e-10
    std_r = np.std(ref) + 1e-10

    # ∂ρ/∂ŷ
    d_rho_d_ŷ = (r_c / (n * std_ŷ * std_r)
                 - ŷ_c * np.dot(ŷ_c, r_c) / (n * std_ŷ ** 3 * std_r))

    # Chain rule: ∂ρ/∂w = P.T · ∂ρ/∂ŷ
    return P.T @ d_rho_d_ŷ


