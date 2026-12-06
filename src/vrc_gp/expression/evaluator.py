"""Safe vectorized bottom-up expression evaluation with per-node diagnostics."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from vrc_gp.expression.nodes import ConstantNode, Node, OperatorNode, VariableNode
from vrc_gp.expression.tree import ExpressionTree

DIV_ZERO_EPS: float = 1e-12
OVERFLOW_LIMIT: float = 1e9


@dataclass(frozen=True)
class EvalNodeDiagnostic:
    """Diagnostic summary for a single AST node evaluated over an input batch."""

    node: Node
    values: np.ndarray
    has_invalid: bool
    n_invalid: int
    invalid_reason: str | None


@dataclass(frozen=True)
class EvalResult:
    """Complete evaluation result and per-node diagnostics for an expression tree."""

    values: np.ndarray
    is_valid: bool
    diagnostics: dict[Node, EvalNodeDiagnostic]


def validate_input_matrix(tree: ExpressionTree, X: np.ndarray) -> np.ndarray:
    """Validate ``X`` as a 2D float64 matrix compatible with all tree variable indices."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(
            f"Expected 2D input array X, got {X_arr.ndim}D with shape {X_arr.shape}"
        )
    n_features = X_arr.shape[1]
    for node in tree.traverse():
        if isinstance(node, VariableNode) and node.index >= n_features:
            raise ValueError(
                f"VariableNode index {node.index} is out of bounds for X with "
                f"{n_features} feature(s)"
            )
    return X_arr


def _mask_non_finite_and_overflow(
    values: np.ndarray,
    existing_reason: str | None = None,
) -> tuple[np.ndarray, str | None]:
    """Replace non-finite or overflowed (>1e9) entries with ``np.nan``."""
    out = np.asarray(values, dtype=np.float64)
    valid = np.abs(out) <= OVERFLOW_LIMIT
    if valid.all():
        return out, existing_reason

    out = np.where(valid, out, np.nan)
    reason = existing_reason
    if reason is None:
        reason = "overflow" if np.any(np.isfinite(values) & ~valid) else "non_finite"
    return out, reason


def apply_operator_fast(
    operator: str,
    child_values: list[np.ndarray],
) -> tuple[np.ndarray, str | None]:
    """Apply an operator to child arrays (caller must hold ``np.errstate``)."""
    reason: str | None = None
    if operator == "+":
        raw = child_values[0] + child_values[1]
    elif operator == "-":
        raw = child_values[0] - child_values[1]
    elif operator == "*":
        raw = child_values[0] * child_values[1]
    elif operator == "/":
        left_vals, right_vals = child_values[0], child_values[1]
        bad_denom = np.abs(right_vals) < DIV_ZERO_EPS
        if bad_denom.any():
            reason = "div_zero"
            safe_denom = np.where(bad_denom, 1.0, right_vals)
            raw = np.where(bad_denom, np.nan, left_vals / safe_denom)
        else:
            raw = left_vals / right_vals
    elif operator == "square":
        u_vals = child_values[0]
        raw = u_vals * u_vals
    elif operator == "sqrt":
        u_vals = child_values[0]
        bad_sqrt = u_vals < 0.0
        if bad_sqrt.any():
            reason = "domain_sqrt"
            safe_u = np.where(bad_sqrt, 0.0, u_vals)
            raw = np.where(bad_sqrt, np.nan, np.sqrt(safe_u))
        else:
            raw = np.sqrt(u_vals)
    elif operator == "log":
        u_vals = child_values[0]
        bad_log = u_vals <= 0.0
        if bad_log.any():
            reason = "domain_log"
            safe_u = np.where(bad_log, 1.0, u_vals)
            raw = np.where(bad_log, np.nan, np.log(safe_u))
        else:
            raw = np.log(u_vals)
    else:
        raise ValueError(f"Unsupported operator {operator!r}")

    return _mask_non_finite_and_overflow(raw, existing_reason=reason)


def apply_operator(
    operator: str,
    child_values: list[np.ndarray],
) -> tuple[np.ndarray, str | None]:
    """Apply an operator safely to precomputed child arrays and mask invalid entries."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return apply_operator_fast(operator, child_values)


def _eval_fast(
    node: Node,
    X_arr: np.ndarray,
    n_features: int,
) -> np.ndarray | float:
    """Fast diagnostic-free bottom-up evaluation returning 1D array or scalar float."""
    if isinstance(node, ConstantNode):
        val = node.value
        return val if abs(val) <= OVERFLOW_LIMIT else np.nan

    if isinstance(node, VariableNode):
        idx = node.index
        if idx >= n_features:
            raise ValueError(
                f"VariableNode index {idx} is out of bounds for X with "
                f"{n_features} feature(s)"
            )
        col = X_arr[:, idx]
        valid = np.abs(col) <= OVERFLOW_LIMIT
        if valid.all():
            return col
        return np.where(valid, col, np.nan)

    if isinstance(node, OperatorNode):
        op = node.operator
        children = node.children
        if op == "+":
            raw = _eval_fast(children[0], X_arr, n_features) + _eval_fast(
                children[1], X_arr, n_features
            )
        elif op == "-":
            raw = _eval_fast(children[0], X_arr, n_features) - _eval_fast(
                children[1], X_arr, n_features
            )
        elif op == "*":
            raw = _eval_fast(children[0], X_arr, n_features) * _eval_fast(
                children[1], X_arr, n_features
            )
        elif op == "/":
            left = _eval_fast(children[0], X_arr, n_features)
            right = _eval_fast(children[1], X_arr, n_features)
            if isinstance(right, float):
                if not (DIV_ZERO_EPS <= abs(right) <= OVERFLOW_LIMIT):
                    return np.nan
                raw = left / right
            else:
                bad_denom = np.abs(right) < DIV_ZERO_EPS
                if bad_denom.any():
                    raw = np.where(
                        bad_denom,
                        np.nan,
                        left / np.where(bad_denom, 1.0, right),
                    )
                else:
                    raw = left / right
        elif op == "square":
            u = _eval_fast(children[0], X_arr, n_features)
            raw = u * u
        elif op == "sqrt":
            u = _eval_fast(children[0], X_arr, n_features)
            if isinstance(u, float):
                if not (0.0 <= u <= OVERFLOW_LIMIT):
                    return np.nan
                raw = math.sqrt(u)
            else:
                bad_sqrt = u < 0.0
                if bad_sqrt.any():
                    raw = np.where(
                        bad_sqrt,
                        np.nan,
                        np.sqrt(np.where(bad_sqrt, 0.0, u)),
                    )
                else:
                    raw = np.sqrt(u)
        elif op == "log":
            u = _eval_fast(children[0], X_arr, n_features)
            if isinstance(u, float):
                if not (0.0 < u <= OVERFLOW_LIMIT):
                    return np.nan
                raw = math.log(u)
            else:
                bad_log = u <= 0.0
                if bad_log.any():
                    raw = np.where(
                        bad_log,
                        np.nan,
                        np.log(np.where(bad_log, 1.0, u)),
                    )
                else:
                    raw = np.log(u)
        else:
            raise ValueError(f"Unsupported operator {op!r}")

        if isinstance(raw, float):
            return raw if abs(raw) <= OVERFLOW_LIMIT else np.nan
        valid = np.abs(raw) <= OVERFLOW_LIMIT
        if valid.all():
            return raw
        return np.where(valid, raw, np.nan)

    raise TypeError(f"Unsupported AST node type: {type(node).__name__}")


def evaluate_node_bottom_up(
    node: Node,
    X_arr: np.ndarray,
    diagnostics: dict[Node, EvalNodeDiagnostic] | None = None,
) -> np.ndarray:
    """Evaluate ``node`` bottom-up on validated 2D float64 ``X_arr``."""
    n_samples = X_arr.shape[0]
    reason: str | None = None

    if isinstance(node, ConstantNode):
        raw = np.full(n_samples, node.value, dtype=np.float64)
        out, reason = _mask_non_finite_and_overflow(raw)
    elif isinstance(node, VariableNode):
        col = X_arr[:, node.index]
        out, reason = _mask_non_finite_and_overflow(col)
    elif isinstance(node, OperatorNode):
        child_vals = [
            evaluate_node_bottom_up(child, X_arr, diagnostics)
            for child in node.children
        ]
        out, reason = apply_operator_fast(node.operator, child_vals)
    else:
        raise TypeError(f"Unsupported AST node type: {type(node).__name__}")

    out = np.asarray(out, dtype=np.float64).reshape((n_samples,))
    if diagnostics is not None:
        n_invalid = int(np.sum(~np.isfinite(out)))
        diagnostics[node] = EvalNodeDiagnostic(
            node=node,
            values=out,
            has_invalid=n_invalid > 0,
            n_invalid=n_invalid,
            invalid_reason=reason if n_invalid > 0 else None,
        )
    return out


def evaluate_with_diagnostics(tree: ExpressionTree, X: np.ndarray) -> EvalResult:
    """Safely evaluate ``tree`` bottom-up on ``X`` and return per-node diagnostics."""
    X_arr = validate_input_matrix(tree, X)
    diagnostics: dict[Node, EvalNodeDiagnostic] = {}
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        values = evaluate_node_bottom_up(tree.root, X_arr, diagnostics=diagnostics)
    is_valid = bool(np.isfinite(values).all())
    return EvalResult(values=values, is_valid=is_valid, diagnostics=diagnostics)


def evaluate(tree: ExpressionTree, X: np.ndarray) -> np.ndarray:
    """Safely evaluate ``tree`` on ``X``, returning ``np.nan`` for invalid entries."""
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(
            f"Expected 2D input array X, got {X_arr.ndim}D with shape {X_arr.shape}"
        )
    n_samples, n_features = X_arr.shape
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        res = _eval_fast(tree.root, X_arr, n_features)

    if isinstance(res, np.ndarray) and res.ndim == 1:
        if isinstance(tree.root, VariableNode):
            return np.array(res, dtype=np.float64, copy=True)
        return res

    val = float(res)
    if not (abs(val) <= OVERFLOW_LIMIT):
        val = np.nan
    return np.full(n_samples, val, dtype=np.float64)
