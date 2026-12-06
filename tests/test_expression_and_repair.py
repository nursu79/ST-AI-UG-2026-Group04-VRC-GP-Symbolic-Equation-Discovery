"""Unit tests for VRC-GP Stage 2a expression AST, safe evaluation, and P3 repair."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

SRC_ROOT = str(Path(__file__).resolve().parents[1] / "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

from vrc_gp import (  # noqa: E402
    BINARY_OPERATORS,
    UNARY_OPERATORS,
    ConstantNode,
    ExpressionTree,
    OperatorNode,
    VariableNode,
    evaluate,
    evaluate_with_diagnostics,
    repair_tree,
)
from vrc_gp.gp import repair_tree_with_values  # noqa: E402


def test_operator_constants() -> None:
    """Verify binary and unary operator tuples match specification."""
    assert BINARY_OPERATORS == ("+", "-", "*", "/")
    assert UNARY_OPERATORS == ("square", "sqrt", "log")


def test_node_validation_and_arity_errors() -> None:
    """Validate ConstantNode, VariableNode, and OperatorNode invariants."""
    c = ConstantNode(2)
    assert isinstance(c.value, float) and c.value == 2.0

    with pytest.raises(TypeError):
        ConstantNode(True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ConstantNode("1.0")  # type: ignore[arg-type]

    v0 = VariableNode(0)
    assert v0.index == 0
    with pytest.raises(ValueError):
        VariableNode(-1)
    with pytest.raises(TypeError):
        VariableNode(True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        VariableNode(1.5)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        OperatorNode("^", [v0, c])
    with pytest.raises(ValueError):
        OperatorNode("+", [v0])
    with pytest.raises(ValueError):
        OperatorNode("+", [v0, c, v0])
    with pytest.raises(ValueError):
        OperatorNode("sqrt", [])
    with pytest.raises(ValueError):
        OperatorNode("log", [v0, c])
    with pytest.raises(TypeError):
        OperatorNode("square", ["not_a_node"])  # type: ignore[list-item]

    op_node = OperatorNode("/", [v0, c])
    with pytest.raises(ValueError):
        op_node.operator = "sqrt"
    op_node.operator = "*"
    assert op_node.operator == "*"


def test_expression_tree_structure_copy_render_sympy_constants() -> None:
    """Verify size, depth, traverse, copy independence, render, to_sympy, constant_nodes."""
    leaf_tree = ExpressionTree(VariableNode(0))
    assert leaf_tree.size() == 1
    assert leaf_tree.depth() == 0
    assert ExpressionTree(OperatorNode("sqrt", [VariableNode(0)])).depth() == 1

    c_half = ConstantNode(0.5)
    c_two = ConstantNode(2.0)
    x0 = VariableNode(0)
    x1 = VariableNode(1)
    sq_x1 = OperatorNode("square", [x1])
    mul_left = OperatorNode("*", [c_half, x0])
    root = OperatorNode("*", [mul_left, sq_x1])
    tree = ExpressionTree(root)

    assert tree.size() == 6
    assert tree.depth() == 2

    preorder = tree.traverse()
    assert preorder == [root, mul_left, c_half, x0, sq_x1, x1]

    # Constant nodes returned in pre-order as live references
    tree_with_two_consts = ExpressionTree(
        OperatorNode(
            "+",
            [OperatorNode("*", [c_half, x0]), OperatorNode("sqrt", [c_two])],
        )
    )
    consts = tree_with_two_consts.constant_nodes()
    assert len(consts) == 2
    assert consts[0] is c_half
    assert consts[1] is c_two

    # Independent deep copy
    copied = tree.copy()
    assert copied is not tree
    assert copied.root is not tree.root
    assert copied.render() == tree.render()
    copied_consts = copied.constant_nodes()
    assert copied_consts[0] is not c_half
    copied_consts[0].value = 9.0
    assert c_half.value == 0.5
    assert tree.render() == "((0.5 * X_0) * square(X_1))"

    # SymPy conversion
    sym_expr = tree.to_sympy()
    X_0, X_1 = sp.Symbol("X_0"), sp.Symbol("X_1")
    expected_sym = 0.5 * X_0 * (X_1**2)
    assert sp.simplify(sym_expr - expected_sym) == 0

    complex_tree = ExpressionTree(
        OperatorNode("+", [OperatorNode("sqrt", [x0]), OperatorNode("log", [x1])])
    )
    assert sp.simplify(
        complex_tree.to_sympy() - (sp.sqrt(X_0) + sp.log(X_1))
    ) == 0


def test_evaluate_accuracy_and_input_validation() -> None:
    """Verify exact vectorized evaluation on 0.5 * X_0 * X_1^2 and X validation."""
    tree = ExpressionTree(
        OperatorNode(
            "*",
            [
                OperatorNode("*", [ConstantNode(0.5), VariableNode(0)]),
                OperatorNode("square", [VariableNode(1)]),
            ],
        )
    )
    X = np.array([[1.0, 2.0], [3.0, 4.0], [-2.5, 3.0]], dtype=np.float64)
    y = evaluate(tree, X)
    expected = 0.5 * X[:, 0] * (X[:, 1] ** 2)

    assert y.dtype == np.float64
    assert y.shape == (3,)
    np.testing.assert_allclose(y, expected, rtol=1e-12, atol=1e-12)

    with pytest.raises(ValueError):
        evaluate(tree, np.array([1.0, 2.0]))  # 1D rejected
    with pytest.raises(ValueError):
        evaluate(tree, np.array([[1.0], [2.0]]))  # missing X_1


def test_evaluate_reports_nan_silently_for_invalid_ops() -> None:
    """Invalid div/sqrt/log/overflow return np.nan without warnings or fake values."""
    X = np.array([[1.0, 0.0], [2.0, -4.0], [3.0, 1e-13]], dtype=np.float64)

    div_tree = ExpressionTree(OperatorNode("/", [VariableNode(0), VariableNode(1)]))
    sqrt_tree = ExpressionTree(OperatorNode("sqrt", [VariableNode(1)]))
    log_tree = ExpressionTree(OperatorNode("log", [VariableNode(1)]))
    overflow_tree = ExpressionTree(
        OperatorNode("*", [ConstantNode(1e6), ConstantNode(1e6)])
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        div_res = evaluate_with_diagnostics(div_tree, X)
        sqrt_res = evaluate_with_diagnostics(sqrt_tree, X)
        log_res = evaluate_with_diagnostics(log_tree, X)
        ovf_res = evaluate_with_diagnostics(overflow_tree, X)

    assert len(caught) == 0

    assert not div_res.is_valid
    assert np.isnan(div_res.values[0])  # 1.0 / 0.0
    assert np.isclose(div_res.values[1], -0.5)  # 2.0 / -4.0
    assert np.isnan(div_res.values[2])  # |1e-13| < 1e-12
    assert div_res.diagnostics[div_tree.root].invalid_reason == "div_zero"

    assert not sqrt_res.is_valid
    assert np.isclose(sqrt_res.values[0], 0.0)
    assert np.isnan(sqrt_res.values[1])  # sqrt(-4.0)
    assert np.isclose(sqrt_res.values[2], np.sqrt(1e-13))
    assert sqrt_res.diagnostics[sqrt_tree.root].invalid_reason == "domain_sqrt"

    assert not log_res.is_valid
    assert np.isnan(log_res.values[0])  # log(0.0)
    assert np.isnan(log_res.values[1])  # log(-4.0)
    assert np.isfinite(log_res.values[2])  # log(1e-13) is finite, repaired by P3
    assert log_res.diagnostics[log_tree.root].invalid_reason == "domain_log"

    assert not ovf_res.is_valid
    assert np.all(np.isnan(ovf_res.values))
    assert ovf_res.diagnostics[overflow_tree.root].invalid_reason == "overflow"


def test_repair_tree_div_zero_and_does_not_mutate_input() -> None:
    """Repair X_0 / (X_1 - X_1) without mutating the original tree."""
    X = np.array([[1.0, 2.0], [3.0, -1.0], [5.0, 0.5]], dtype=np.float64)
    orig = ExpressionTree(
        OperatorNode(
            "/",
            [VariableNode(0), OperatorNode("-", [VariableNode(1), VariableNode(1)])],
        )
    )
    orig_render = orig.render()

    repaired, n_repairs, breakdown = repair_tree(orig, X, max_depth=4)

    assert orig.render() == orig_render  # Input tree untouched
    assert n_repairs == 1
    assert breakdown == {"div_zero": 1, "domain_sqrt": 0, "domain_log": 0, "overflow": 0}
    assert repaired.depth() <= 4
    vals = evaluate(repaired, X)
    assert np.all(np.isfinite(vals))
    # X_0 / (1 + (X_1 - X_1)^2) == X_0
    np.testing.assert_allclose(vals, X[:, 0], rtol=1e-12, atol=1e-12)

    # Constant denominator mutation preserves sign for tiny non-zero constants
    const_div = ExpressionTree(OperatorNode("/", [VariableNode(0), ConstantNode(-1e-8)]))
    repaired_c, n_c, bd_c = repair_tree(const_div, X, max_depth=4)
    assert n_c == 1 and bd_c["div_zero"] == 1
    np.testing.assert_allclose(evaluate(repaired_c, X), -X[:, 0])


def test_repair_tree_sqrt_and_log_domain() -> None:
    """Repair sqrt(-X_0), log(-X_0), and negative constant arguments."""
    X = np.array([[1.0, 2.0], [3.0, 4.0], [0.5, 0.0]], dtype=np.float64)

    sqrt_tree = ExpressionTree(
        OperatorNode("sqrt", [OperatorNode("-", [ConstantNode(0.0), VariableNode(0)])])
    )
    rep_sqrt, n_sqrt, bd_sqrt = repair_tree(sqrt_tree, X, max_depth=4)
    assert n_sqrt == 1
    assert bd_sqrt["domain_sqrt"] == 1
    assert rep_sqrt.depth() <= 4
    vals_sqrt = evaluate(rep_sqrt, X)
    assert np.all(np.isfinite(vals_sqrt))
    np.testing.assert_allclose(vals_sqrt, np.abs(X[:, 0]), rtol=1e-12, atol=1e-12)

    log_tree = ExpressionTree(
        OperatorNode("log", [OperatorNode("-", [ConstantNode(0.0), VariableNode(0)])])
    )
    rep_log, n_log, bd_log = repair_tree(log_tree, X, max_depth=4)
    assert n_log == 1
    assert bd_log["domain_log"] == 1
    assert rep_log.depth() <= 4
    vals_log = evaluate(rep_log, X)
    assert np.all(np.isfinite(vals_log))
    np.testing.assert_allclose(vals_log, np.log(1.0 + X[:, 0] ** 2), rtol=1e-12)

    # Constant domain repairs
    const_sqrt = ExpressionTree(OperatorNode("sqrt", [ConstantNode(-3.0)]))
    rep_cs, n_cs, bd_cs = repair_tree(const_sqrt, X, max_depth=4)
    assert n_cs == 1 and bd_cs["domain_sqrt"] == 1
    np.testing.assert_allclose(evaluate(rep_cs, X), np.sqrt(4.0))

    const_log = ExpressionTree(OperatorNode("log", [ConstantNode(0.0)]))
    rep_cl, n_cl, bd_cl = repair_tree(const_log, X, max_depth=4)
    assert n_cl == 1 and bd_cl["domain_log"] == 1
    np.testing.assert_allclose(evaluate(rep_cl, X), np.log(1.0))


def test_repair_tree_overflow_pruning_prefers_variable_child() -> None:
    """Overflowing nodes prune in-place to a finite variable child or ConstantNode(1.0)."""
    X = np.array([[2.0, 3.0], [4.0, 5.0]], dtype=np.float64)

    # X_0 * 1e9 overflows (2e9, 4e9 > 1e9); prefers VariableNode(0) over ConstantNode(1e9)
    ovf_var = ExpressionTree(OperatorNode("*", [ConstantNode(1e9), VariableNode(0)]))
    rep_var, n_var, bd_var = repair_tree(ovf_var, X, max_depth=4)
    assert n_var == 1
    assert bd_var["overflow"] == 1
    assert isinstance(rep_var.root, VariableNode) and rep_var.root.index == 0
    np.testing.assert_allclose(evaluate(rep_var, X), X[:, 0])

    # Neither child finite after domain wrap overflow -> falls back to ConstantNode(1.0)
    ovf_both = ExpressionTree(
        OperatorNode("sqrt", [OperatorNode("-", [VariableNode(0), ConstantNode(1e5)])])
    )
    rep_both, n_both, bd_both = repair_tree(ovf_both, X, max_depth=4)
    assert bd_both["domain_sqrt"] == 1
    assert bd_both["overflow"] == 1
    assert n_both == 2
    assert isinstance(rep_both.root, ConstantNode) and rep_both.root.value == 1.0
    np.testing.assert_allclose(evaluate(rep_both, X), np.ones(2))


def test_repair_tree_global_depth_limit_stress() -> None:
    """Trees already at max_depth with deep invalid /, log, or sqrt must stay <= max_depth."""
    X = np.array([[1.0, 0.0], [2.0, -2.0], [3.0, 4.0]], dtype=np.float64)
    max_depth = 4

    # 1. Invalid '/' at depth 3 (children at depth 4 == max_depth)
    deep_div = ExpressionTree(
        OperatorNode(
            "+",
            [
                ConstantNode(1.0),
                OperatorNode(
                    "*",
                    [
                        ConstantNode(2.0),
                        OperatorNode(
                            "+",
                            [
                                ConstantNode(3.0),
                                OperatorNode("/", [VariableNode(0), VariableNode(1)]),
                            ],
                        ),
                    ],
                ),
            ],
        )
    )
    assert deep_div.depth() == 4
    rep_div, n_div, bd_div = repair_tree(deep_div, X, max_depth=max_depth)
    assert n_div == 1 and bd_div["div_zero"] == 1
    assert rep_div.depth() <= max_depth
    assert np.all(np.isfinite(evaluate(rep_div, X)))

    # 2. Invalid 'log' at depth 3 (child at depth 4) AND invalid 'log' at depth 2 (child at depth 3)
    deep_log_d3 = ExpressionTree(
        OperatorNode(
            "+",
            [
                ConstantNode(1.0),
                OperatorNode(
                    "+",
                    [
                        ConstantNode(1.0),
                        OperatorNode(
                            "+",
                            [
                                ConstantNode(1.0),
                                OperatorNode("log", [VariableNode(1)]),
                            ],
                        ),
                    ],
                ),
            ],
        )
    )
    assert deep_log_d3.depth() == 4
    rep_log3, n_log3, bd_log3 = repair_tree(deep_log_d3, X, max_depth=max_depth)
    assert n_log3 == 1 and bd_log3["domain_log"] == 1
    assert rep_log3.depth() <= max_depth
    assert np.all(np.isfinite(evaluate(rep_log3, X)))

    # log at depth 2 with child subtree_depth=1 (would need 2 + 1 + 1 + 2 = 6 > 4)
    deep_log_d2 = ExpressionTree(
        OperatorNode(
            "+",
            [
                ConstantNode(1.0),
                OperatorNode(
                    "+",
                    [
                        ConstantNode(1.0),
                        OperatorNode(
                            "log",
                            [OperatorNode("-", [VariableNode(1), ConstantNode(5.0)])],
                        ),
                    ],
                ),
            ],
        )
    )
    assert deep_log_d2.depth() == 4
    rep_log2, n_log2, bd_log2 = repair_tree(deep_log_d2, X, max_depth=max_depth)
    assert n_log2 == 1 and bd_log2["domain_log"] == 1
    assert rep_log2.depth() <= max_depth
    assert np.all(np.isfinite(evaluate(rep_log2, X)))

    # 3. Invalid 'sqrt' at depth 3 (must swap -> square) vs depth 2 (wraps square -> depth 4)
    deep_sqrt_d3 = ExpressionTree(
        OperatorNode(
            "+",
            [
                ConstantNode(1.0),
                OperatorNode(
                    "+",
                    [
                        ConstantNode(1.0),
                        OperatorNode(
                            "+",
                            [ConstantNode(1.0), OperatorNode("sqrt", [VariableNode(1)])],
                        ),
                    ],
                ),
            ],
        )
    )
    assert deep_sqrt_d3.depth() == 4
    rep_sqrt3, n_sqrt3, bd_sqrt3 = repair_tree(deep_sqrt_d3, X, max_depth=max_depth)
    assert n_sqrt3 == 1 and bd_sqrt3["domain_sqrt"] == 1
    assert rep_sqrt3.depth() <= max_depth
    assert np.all(np.isfinite(evaluate(rep_sqrt3, X)))

    deep_sqrt_d2 = ExpressionTree(
        OperatorNode(
            "+",
            [
                ConstantNode(1.0),
                OperatorNode(
                    "+",
                    [
                        ConstantNode(1.0),
                        OperatorNode("sqrt", [VariableNode(1)]),
                    ],
                ),
            ],
        )
    )
    assert deep_sqrt_d2.depth() == 3
    rep_sqrt2, n_sqrt2, bd_sqrt2 = repair_tree(deep_sqrt_d2, X, max_depth=max_depth)
    assert n_sqrt2 == 1 and bd_sqrt2["domain_sqrt"] == 1
    assert rep_sqrt2.depth() == 4
    assert np.all(np.isfinite(evaluate(rep_sqrt2, X)))
    # sqrt(square(X_1)) == |X_1|
    np.testing.assert_allclose(evaluate(rep_sqrt2, X), 2.0 + np.abs(X[:, 1]))


def test_repair_tree_nested_multi_fault_bottom_up() -> None:
    """Nested sqrt(X_0 / (X_1 - X_1)) with negative X_0 repairs both faults cleanly."""
    X = np.array([[-2.0, 1.0], [-4.0, 3.0]], dtype=np.float64)
    tree = ExpressionTree(
        OperatorNode(
            "sqrt",
            [
                OperatorNode(
                    "/",
                    [
                        VariableNode(0),
                        OperatorNode("-", [VariableNode(1), VariableNode(1)]),
                    ],
                )
            ],
        )
    )
    # At max_depth=5, wrapping u in square(u) would reach depth 6, so sqrt swaps -> square
    repaired_d5, n_d5, bd_d5 = repair_tree(tree, X, max_depth=5)
    assert n_d5 == 2
    assert bd_d5 == {"div_zero": 1, "domain_sqrt": 1, "domain_log": 0, "overflow": 0}
    assert repaired_d5.depth() <= 5
    vals_d5 = evaluate(repaired_d5, X)
    assert np.all(np.isfinite(vals_d5))
    np.testing.assert_allclose(vals_d5, X[:, 0] ** 2, rtol=1e-12, atol=1e-12)

    # At max_depth=6, sqrt can wrap u in square(u), giving |X_0|
    repaired_d6, n_d6, bd_d6 = repair_tree(tree, X, max_depth=6)
    assert n_d6 == 2
    assert bd_d6 == {"div_zero": 1, "domain_sqrt": 1, "domain_log": 0, "overflow": 0}
    assert repaired_d6.depth() == 6
    vals_d6 = evaluate(repaired_d6, X)
    assert np.all(np.isfinite(vals_d6))
    np.testing.assert_allclose(vals_d6, np.abs(X[:, 0]), rtol=1e-12, atol=1e-12)


def test_fast_evaluator_scalar_leaf_and_repair_with_values() -> None:
    """Verify scalar constant trees, variable-leaf immutability, and repair_tree_with_values."""
    X = np.array([[2.0, -3.0], [4.0, 5.0]], dtype=np.float64)

    # Constant-only tree and constant overflow
    const_tree = ExpressionTree(OperatorNode("+", [ConstantNode(2.0), ConstantNode(3.0)]))
    y_const = evaluate(const_tree, X)
    assert y_const.shape == (2,) and y_const.dtype == np.float64
    np.testing.assert_allclose(y_const, [5.0, 5.0])

    const_ovf = ExpressionTree(OperatorNode("*", [ConstantNode(1e6), ConstantNode(1e6)]))
    assert np.all(np.isnan(evaluate(const_ovf, X)))

    # Bare VariableNode output mutation must not mutate X
    var_tree = ExpressionTree(VariableNode(0))
    y_var = evaluate(var_tree, X)
    y_var[0] = -999.0
    assert X[0, 0] == 2.0

    # repair_tree_with_values matches evaluate(repaired, X)
    bad_tree = ExpressionTree(OperatorNode("log", [VariableNode(1)]))
    repaired, n_rep, bd, vals = repair_tree_with_values(bad_tree, X, max_depth=4)
    assert n_rep == 1 and bd["domain_log"] == 1
    assert vals.shape == (2,) and vals.dtype == np.float64
    np.testing.assert_allclose(vals, evaluate(repaired, X), rtol=1e-12, atol=1e-12)
