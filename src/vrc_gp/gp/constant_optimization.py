"""P4 numerical constant optimization within strict speed budget."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize

from vrc_gp.expression.evaluator import OVERFLOW_LIMIT
from vrc_gp.expression.nodes import ConstantNode
from vrc_gp.expression.tree import ExpressionTree
from vrc_gp.gp.fitness import INVALID_FITNESS, calculate_rmse


def _assign_constants(const_nodes: list[ConstantNode], params: np.ndarray) -> None:
    """Write ``params`` into ``const_nodes`` in-place."""
    for node, val in zip(const_nodes, params):
        node.value = float(val)


def _eval_candidate(
    work_tree: ExpressionTree,
    const_nodes: list[ConstantNode],
    params: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
) -> float:
    """Evaluate RMSE for candidate parameter vector ``params`` safely."""
    arr = np.asarray(params, dtype=np.float64).reshape(-1)
    if arr.shape[0] != len(const_nodes):
        return INVALID_FITNESS
    if not np.all(np.isfinite(arr)) or float(np.max(np.abs(arr))) > OVERFLOW_LIMIT:
        return INVALID_FITNESS
    _assign_constants(const_nodes, arr)
    return calculate_rmse(work_tree, X, y)


def optimize_constants(
    tree: ExpressionTree,
    X: np.ndarray,
    y: np.ndarray,
    max_iterations: int = 40,
    polish: bool = False,
) -> ExpressionTree:
    """Optimize ``ConstantNode`` values on a copy of ``tree`` without mutating input.

    When ``polish=False``, runs only Nelder-Mead (bounded by ``max_iterations``).
    When ``polish=True``, runs Powell followed by Nelder-Mead from the Powell solution.
    If optimization fails or does not strictly improve finite RMSE, restores original
    constants.
    """
    if max_iterations < 1:
        raise ValueError(f"max_iterations must be >= 1, got {max_iterations}")

    work_tree = tree.copy()
    const_nodes = work_tree.constant_nodes()
    if len(const_nodes) == 0:
        return work_tree

    x0 = np.array([node.value for node in const_nodes], dtype=np.float64)
    base_rmse = calculate_rmse(work_tree, X, y)
    best_params = x0.copy()
    best_rmse = base_rmse

    def _objective(params: np.ndarray) -> float:
        return _eval_candidate(work_tree, const_nodes, params, X, y)

    if not polish:
        try:
            res = minimize(
                _objective,
                x0,
                method="Nelder-Mead",
                options={"maxiter": int(max_iterations)},
            )
            cand_rmse = _eval_candidate(work_tree, const_nodes, res.x, X, y)
            if math.isfinite(cand_rmse) and cand_rmse < best_rmse:
                best_rmse = cand_rmse
                best_params = np.array(res.x, dtype=np.float64).reshape(-1)
        except Exception:
            pass
    else:
        nm_start = x0.copy()
        try:
            res_powell = minimize(
                _objective,
                x0,
                method="Powell",
                options={"maxiter": int(max_iterations)},
            )
            powell_x = np.array(res_powell.x, dtype=np.float64).reshape(-1)
            powell_rmse = _eval_candidate(work_tree, const_nodes, powell_x, X, y)
            if math.isfinite(powell_rmse) and powell_rmse < best_rmse:
                best_rmse = powell_rmse
                best_params = powell_x.copy()
                nm_start = powell_x.copy()
            elif np.all(np.isfinite(powell_x)) and float(np.max(np.abs(powell_x))) <= OVERFLOW_LIMIT:
                nm_start = powell_x.copy()
        except Exception:
            pass

        try:
            res_nm = minimize(
                _objective,
                nm_start,
                method="Nelder-Mead",
                options={"maxiter": int(max_iterations)},
            )
            nm_x = np.array(res_nm.x, dtype=np.float64).reshape(-1)
            nm_rmse = _eval_candidate(work_tree, const_nodes, nm_x, X, y)
            if math.isfinite(nm_rmse) and nm_rmse < best_rmse:
                best_rmse = nm_rmse
                best_params = nm_x.copy()
        except Exception:
            pass

    _assign_constants(const_nodes, best_params)
    return work_tree
