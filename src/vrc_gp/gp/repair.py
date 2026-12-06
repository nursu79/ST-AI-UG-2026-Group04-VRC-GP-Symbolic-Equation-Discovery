"""P3 bottom-up structural AST validity repair with global depth enforcement."""

from __future__ import annotations

import math

import numpy as np

from vrc_gp.expression.evaluator import OVERFLOW_LIMIT, apply_operator_fast
from vrc_gp.expression.nodes import ConstantNode, Node, OperatorNode, VariableNode
from vrc_gp.expression.tree import ExpressionTree

REPAIR_DIV_EPS: float = 1e-6
REPAIR_LOG_EPS: float = 1e-9
_ONE_SCALAR: np.float64 = np.float64(1.0)


def _contains_variable(node: Node) -> bool:
    """Return True if the subtree rooted at ``node`` contains any VariableNode."""
    if isinstance(node, VariableNode):
        return True
    if isinstance(node, OperatorNode):
        return any(_contains_variable(child) for child in node.children)
    return False


def _is_finite_batch(values: np.ndarray) -> bool:
    """Return True iff every entry is finite and within ``[-OVERFLOW_LIMIT, OVERFLOW_LIMIT]``."""
    if values.size == 0:
        return True
    return bool((np.abs(values) <= OVERFLOW_LIMIT).all())


def _prune_to_finite_child(
    node: OperatorNode,
    child_values: list[np.ndarray],
) -> tuple[Node, np.ndarray]:
    """Select a finite child subtree (preferring variable-containing), or ``ConstantNode(1.0)``."""
    finite_candidates: list[tuple[Node, np.ndarray]] = [
        (child, vals)
        for child, vals in zip(node.children, child_values)
        if _is_finite_batch(vals)
    ]
    for child, vals in finite_candidates:
        if _contains_variable(child):
            return child, vals
    if finite_candidates:
        return finite_candidates[0]

    n_samples = child_values[0].shape[0] if child_values else 0
    return ConstantNode(1.0), np.broadcast_to(_ONE_SCALAR, (n_samples,))


def _wrap_one_plus_square(
    child: Node,
    child_vals: np.ndarray,
) -> tuple[OperatorNode, np.ndarray]:
    """Wrap ``child`` as ``1.0 + square(child)`` and compute its output values."""
    wrapped = OperatorNode("+", [ConstantNode(1.0), OperatorNode("square", [child])])
    sq_vals, _ = apply_operator_fast("square", [child_vals])
    ones = np.broadcast_to(_ONE_SCALAR, child_vals.shape)
    wrapped_vals, _ = apply_operator_fast("+", [ones, sq_vals])
    return wrapped, wrapped_vals


def _wrap_square(
    child: Node,
    child_vals: np.ndarray,
) -> tuple[OperatorNode, np.ndarray]:
    """Wrap ``child`` as ``square(child)`` and compute its output values."""
    wrapped = OperatorNode("square", [child])
    wrapped_vals, _ = apply_operator_fast("square", [child_vals])
    return wrapped, wrapped_vals


def _repair_node(
    node: Node,
    X_arr: np.ndarray,
    n_samples: int,
    n_features: int,
    current_depth: int,
    max_depth: int,
    breakdown: dict[str, int],
) -> tuple[Node, np.ndarray]:
    """Recursively repair ``node`` bottom-up while enforcing ``max_depth``."""
    if isinstance(node, ConstantNode):
        if not math.isfinite(node.value) or abs(node.value) > OVERFLOW_LIMIT:
            node.value = 1.0
            breakdown["overflow"] += 1
        vals = np.broadcast_to(np.float64(node.value), (n_samples,))
        return node, vals

    if isinstance(node, VariableNode):
        idx = node.index
        if idx >= n_features:
            raise ValueError(
                f"VariableNode index {idx} is out of bounds for X with "
                f"{n_features} feature(s)"
            )
        col = X_arr[:, idx]
        if not _is_finite_batch(col):
            breakdown["overflow"] += 1
            return ConstantNode(1.0), np.broadcast_to(_ONE_SCALAR, (n_samples,))
        return node, col

    if not isinstance(node, OperatorNode):
        raise TypeError(f"Unsupported AST node type: {type(node).__name__}")

    # 1. Bottom-up pass: repair all children first at current_depth + 1.
    child_values: list[np.ndarray] = []
    for idx, child in enumerate(node.children):
        repaired_child, c_vals = _repair_node(
            child, X_arr, n_samples, n_features, current_depth + 1, max_depth, breakdown
        )
        node.children[idx] = repaired_child
        child_values.append(c_vals)

    # 2. Domain-specific operator repairs when batch is non-empty.
    if n_samples > 0:
        if node.operator == "/":
            right = node.children[1]
            v_right = child_values[1]
            min_abs = float(np.abs(v_right).min())
            if not (math.isfinite(min_abs) and min_abs >= REPAIR_DIV_EPS):
                if isinstance(right, ConstantNode):
                    if not math.isfinite(right.value) or right.value == 0.0:
                        right.value = 1.0
                    else:
                        right.value = math.copysign(1.0, right.value)
                    child_values[1] = np.broadcast_to(
                        np.float64(right.value), (n_samples,)
                    )
                elif (current_depth + 1) + right.subtree_depth() + 2 <= max_depth:
                    wrapped, wrapped_vals = _wrap_one_plus_square(right, v_right)
                    node.children[1] = wrapped
                    child_values[1] = wrapped_vals
                else:
                    node.operator = "*"
                breakdown["div_zero"] += 1

        elif node.operator == "sqrt":
            u = node.children[0]
            v_u = child_values[0]
            min_u = float(v_u.min())
            if not (math.isfinite(min_u) and min_u >= 0.0):
                if isinstance(u, ConstantNode):
                    u.value = 1.0 if not math.isfinite(u.value) else abs(u.value) + 1.0
                    child_values[0] = np.broadcast_to(
                        np.float64(u.value), (n_samples,)
                    )
                elif (current_depth + 1) + u.subtree_depth() + 1 <= max_depth:
                    wrapped, wrapped_vals = _wrap_square(u, v_u)
                    node.children[0] = wrapped
                    child_values[0] = wrapped_vals
                else:
                    node.operator = "square"
                breakdown["domain_sqrt"] += 1

        elif node.operator == "log":
            u = node.children[0]
            v_u = child_values[0]
            min_u = float(v_u.min())
            if not (math.isfinite(min_u) and min_u > REPAIR_LOG_EPS):
                if isinstance(u, ConstantNode):
                    u.value = 1.0 if not math.isfinite(u.value) else abs(u.value) + 1.0
                    child_values[0] = np.broadcast_to(
                        np.float64(u.value), (n_samples,)
                    )
                elif (current_depth + 1) + u.subtree_depth() + 2 <= max_depth:
                    wrapped, wrapped_vals = _wrap_one_plus_square(u, v_u)
                    node.children[0] = wrapped
                    child_values[0] = wrapped_vals
                else:
                    node.operator = "square"
                breakdown["domain_log"] += 1

    # 3. Overflow / non-finite pruning on this operator node.
    node_vals, _ = apply_operator_fast(node.operator, child_values)
    if not _is_finite_batch(node_vals):
        pruned_node, pruned_vals = _prune_to_finite_child(node, child_values)
        breakdown["overflow"] += 1
        return pruned_node, pruned_vals

    return node, node_vals


def repair_tree_with_values(
    tree: ExpressionTree,
    X: np.ndarray,
    max_depth: int = 4,
) -> tuple[ExpressionTree, int, dict[str, int], np.ndarray]:
    """Repair ``tree`` on ``X`` and return ``(repaired_tree, n_repairs, breakdown, values)``."""
    if max_depth < 0:
        raise ValueError(f"max_depth must be >= 0, got {max_depth}")

    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError(
            f"Expected 2D input array X, got {X_arr.ndim}D with shape {X_arr.shape}"
        )
    n_samples, n_features = X_arr.shape

    working_tree = tree.copy()
    breakdown: dict[str, int] = {
        "div_zero": 0,
        "domain_sqrt": 0,
        "domain_log": 0,
        "overflow": 0,
    }

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        repaired_root, repaired_root_vals = _repair_node(
            working_tree.root,
            X_arr,
            n_samples,
            n_features,
            current_depth=0,
            max_depth=max_depth,
            breakdown=breakdown,
        )
    working_tree.root = repaired_root

    n_repairs = sum(breakdown.values())

    if working_tree.depth() > max_depth:
        raise RuntimeError(
            f"Repaired tree depth {working_tree.depth()} exceeds max_depth={max_depth}"
        )
    if not _is_finite_batch(repaired_root_vals):
        raise RuntimeError("Repaired tree produced non-finite evaluation values")

    if isinstance(repaired_root, VariableNode) or not repaired_root_vals.flags.writeable:
        repaired_root_vals = np.array(repaired_root_vals, dtype=np.float64, copy=True)

    return working_tree, n_repairs, breakdown, repaired_root_vals


def repair_tree(
    tree: ExpressionTree,
    X: np.ndarray,
    max_depth: int = 4,
) -> tuple[ExpressionTree, int, dict[str, int]]:
    """Repair invalid domains, division by zero, and overflow on a copy of ``tree``.

    Performs bottom-up in-place AST rewrites on a deep copy of ``tree`` while
    strictly respecting ``max_depth`` via global depth tracking from the root.

    Returns:
        Tuple of ``(repaired_tree, n_repairs, repair_breakdown)``.
    """
    repaired_tree, n_repairs, breakdown, _ = repair_tree_with_values(
        tree, X, max_depth=max_depth
    )
    return repaired_tree, n_repairs, breakdown
