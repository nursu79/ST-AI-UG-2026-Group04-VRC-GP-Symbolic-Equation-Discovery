"""P2 complexity-aware objective and evaluation metrics for VRC-GP."""

from __future__ import annotations

import math

import numpy as np

from vrc_gp.expression.evaluator import OVERFLOW_LIMIT, evaluate
from vrc_gp.expression.tree import ExpressionTree

INVALID_FITNESS: float = 1e12
INVALID_R2: float = -1e12


def _rmse_from_predictions(y_pred: np.ndarray, y_arr: np.ndarray) -> float:
    """Compute finite-checked RMSE from precomputed predictions ``y_pred`` and 1D ``y_arr``."""
    if y_pred.shape[0] != y_arr.shape[0]:
        raise ValueError(
            f"Prediction length {y_pred.shape[0]} does not match target length {y_arr.shape[0]}"
        )

    if not np.all(np.isfinite(y_pred)) or not np.all(np.isfinite(y_arr)):
        return INVALID_FITNESS
    if float(np.max(np.abs(y_pred))) > OVERFLOW_LIMIT:
        return INVALID_FITNESS

    with np.errstate(over="ignore", invalid="ignore"):
        diff = y_pred - y_arr
        mse = float(np.mean(diff * diff))
        rmse = float(math.sqrt(mse)) if math.isfinite(mse) and mse >= 0.0 else INVALID_FITNESS

    if not math.isfinite(rmse) or rmse >= INVALID_FITNESS:
        return INVALID_FITNESS
    return rmse


def calculate_rmse(tree: ExpressionTree, X: np.ndarray, y: np.ndarray) -> float:
    """Compute RMSE of ``tree`` on ``(X, y)``, returning ``INVALID_FITNESS`` if invalid."""
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    if y_arr.size == 0:
        raise ValueError("Target array y must be non-empty")

    y_pred = evaluate(tree, X)
    return _rmse_from_predictions(y_pred, y_arr)


def calculate_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute coefficient of determination R^2 safely, clamping invalid cases to ``-1e12``."""
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if yt.size == 0 or yt.shape[0] != yp.shape[0]:
        raise ValueError(
            f"y_true ({yt.shape}) and y_pred ({yp.shape}) must be non-empty and match in length"
        )

    if not np.all(np.isfinite(yt)) or not np.all(np.isfinite(yp)):
        return INVALID_R2
    if float(np.max(np.abs(yp))) > OVERFLOW_LIMIT:
        return INVALID_R2

    with np.errstate(over="ignore", invalid="ignore"):
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - float(np.mean(yt))) ** 2))

    if not (math.isfinite(ss_res) and math.isfinite(ss_tot)):
        return INVALID_R2

    if ss_tot <= 1e-24:
        return 1.0 if ss_res <= 1e-24 else INVALID_R2

    r2 = 1.0 - (ss_res / ss_tot)
    if not math.isfinite(r2) or r2 < INVALID_R2:
        return INVALID_R2
    return float(r2)


def score_predictions(
    y_pred: np.ndarray,
    y: np.ndarray,
    tree_size: int,
    y_std: float | None = None,
    lam: float = 0.005,
    use_complexity: bool = True,
) -> tuple[float, float]:
    """Compute P2 ``(fitness, rmse)`` directly from precomputed ``y_pred``."""
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    if y_arr.size == 0:
        raise ValueError("Target array y must be non-empty")

    rmse = _rmse_from_predictions(y_pred, y_arr)
    if not math.isfinite(rmse) or rmse >= INVALID_FITNESS:
        return INVALID_FITNESS, INVALID_FITNESS

    std_val = float(np.std(y_arr)) if y_std is None else float(y_std)
    nrmse = rmse / (std_val + 1e-12)
    penalty = (float(lam) * float(tree_size)) if use_complexity else 0.0
    fitness = nrmse + penalty

    if not math.isfinite(fitness) or fitness >= INVALID_FITNESS:
        return INVALID_FITNESS, INVALID_FITNESS
    return float(fitness), float(rmse)


def evaluate_fitness(
    tree: ExpressionTree,
    X: np.ndarray,
    y: np.ndarray,
    y_std: float | None = None,
    lam: float = 0.005,
    use_complexity: bool = True,
) -> tuple[float, float]:
    """Compute P2 ``(fitness, rmse)`` using NRMSE plus optional complexity penalty."""
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    if y_arr.size == 0:
        raise ValueError("Target array y must be non-empty")

    y_pred = evaluate(tree, X)
    return score_predictions(
        y_pred=y_pred,
        y=y_arr,
        tree_size=tree.size(),
        y_std=y_std,
        lam=lam,
        use_complexity=use_complexity,
    )
