"""Unit tests for VRC-GP Stage 2b GP core, operators, P2/P4 modules, and engine."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

SRC_ROOT = str(Path(__file__).resolve().parents[1] / "src")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

from vrc_gp import (  # noqa: E402
    BINARY_OPERATORS,
    INVALID_FITNESS,
    UNARY_OPERATORS,
    ConstantNode,
    ExpressionTree,
    OperatorNode,
    VariableNode,
    VRCGPConfig,
    calculate_r2,
    calculate_rmse,
    config_for_method,
    crossover,
    evaluate,
    evaluate_fitness,
    generate_random_tree,
    get_node_paths,
    get_subtree,
    initialize_population,
    mutate_hoist,
    mutate_point,
    mutate_subtree,
    optimize_constants,
    random_search,
    replace_subtree,
    run_vrc_gp,
    score_predictions,
    tournament_selection,
)


def test_ramped_half_and_half_initialization_invariants() -> None:
    """Verify Ramped Half-and-Half depths, full/grow methods, and max_depth == 0."""
    rng = np.random.default_rng(123)
    pop = initialize_population(population_size=40, n_variables=3, max_depth=4, rng=rng)
    assert len(pop) == 40
    for idx, tree in enumerate(pop):
        expected_depth_cap = [1, 2, 3, 4][(idx // 2) % 4]
        assert 0 <= tree.depth() <= expected_depth_cap
        if idx % 2 == 0:
            # 'full' method reaches exact depth cap
            assert tree.depth() == expected_depth_cap
        assert tree.size() >= 1
        for node in tree.traverse():
            if isinstance(node, VariableNode):
                assert 0 <= node.index < 3

    # max_depth == 0 produces leaf-only trees
    leaf_pop = initialize_population(population_size=8, n_variables=2, max_depth=0, rng=rng)
    assert len(leaf_pop) == 8
    assert all(t.depth() == 0 and t.size() == 1 for t in leaf_pop)

    # Direct generate_random_tree validation
    with pytest.raises(ValueError):
        generate_random_tree(n_variables=0, max_depth=2)
    with pytest.raises(ValueError):
        generate_random_tree(n_variables=2, max_depth=-1)
    with pytest.raises(ValueError):
        generate_random_tree(n_variables=2, max_depth=2, method="invalid")


def test_tournament_selection_nan_inf_and_independent_copy() -> None:
    """Ensure tournament selection minimizes fitness, treats NaN/Inf as +inf, and copies."""
    t0 = ExpressionTree(ConstantNode(0.0))
    t1 = ExpressionTree(VariableNode(0))
    t2 = ExpressionTree(ConstantNode(2.0))
    t3 = ExpressionTree(ConstantNode(3.0))
    pop = [t0, t1, t2, t3]
    scores = [np.nan, 0.25, np.inf, -np.inf]

    rng = np.random.default_rng(7)
    # With tournament_size=4, all 4 participate; t1 (0.25) must beat NaN, +inf, and -inf
    winner = tournament_selection(pop, scores, tournament_size=4, rng=rng)
    assert isinstance(winner.root, VariableNode)
    assert winner is not t1
    assert winner.root is not t1.root

    winner.root.index = 5
    assert t1.root.index == 0

    with pytest.raises(ValueError):
        tournament_selection([], [], tournament_size=2)
    with pytest.raises(ValueError):
        tournament_selection(pop, [1.0, 2.0], tournament_size=2)


def test_tree_paths_crossover_and_mutations_respect_depth_and_immutability() -> None:
    """Verify path utilities, crossover, subtree/point/hoist mutations, and depth caps."""
    rng = np.random.default_rng(99)
    p1 = ExpressionTree(
        OperatorNode(
            "+",
            [
                OperatorNode("*", [ConstantNode(2.0), VariableNode(0)]),
                OperatorNode("square", [VariableNode(1)]),
            ],
        )
    )
    p2 = ExpressionTree(
        OperatorNode(
            "-",
            [
                OperatorNode("sqrt", [OperatorNode("+", [VariableNode(0), ConstantNode(3.0)])]),
                VariableNode(1),
            ],
        )
    )
    p1_orig = p1.render()
    p2_orig = p2.render()

    paths1 = get_node_paths(p1)
    assert paths1[0] == ()
    assert len(paths1) == p1.size()
    sub = get_subtree(p1, (0,))
    assert ExpressionTree(sub).render() == "(2.0 * X_0)"
    replaced = replace_subtree(p1, (1,), VariableNode(0))
    assert replaced.render() == "((2.0 * X_0) + X_0)"
    assert p1.render() == p1_orig

    # Crossover invariants across many trials
    for _ in range(30):
        c1, c2 = crossover(p1, p2, max_depth=3, rng=rng)
        assert c1.depth() <= 3
        assert c2.depth() <= 3
        assert p1.render() == p1_orig
        assert p2.render() == p2_orig

    # Subtree mutation depth invariant
    for _ in range(30):
        m_sub = mutate_subtree(p1, n_variables=2, max_depth=3, rng=rng)
        assert m_sub.depth() <= 3
        assert p1.render() == p1_orig

    # Point mutation changes a node while preserving structure
    changed_count = 0
    for _ in range(25):
        m_pt = mutate_point(p1, n_variables=2, rng=rng)
        assert p1.render() == p1_orig
        assert m_pt.size() == p1.size()
        assert m_pt.depth() == p1.depth()
        if m_pt.render() != p1_orig:
            changed_count += 1
    assert changed_count > 0

    # Single-variable point mutation handles n_variables=1 cleanly
    var_only = ExpressionTree(VariableNode(0))
    m_var1 = mutate_point(var_only, n_variables=1, rng=rng)
    assert isinstance(m_var1.root, ConstantNode)

    # Hoist mutation strictly shrinks non-leaf trees
    for _ in range(15):
        m_hoist = mutate_hoist(p2, rng=rng)
        assert m_hoist.size() < p2.size()
        assert m_hoist.depth() <= p2.depth()
        assert p2.render() == p2_orig

    # Hoist on leaf returns copy
    leaf = ExpressionTree(ConstantNode(1.5))
    leaf_hoisted = mutate_hoist(leaf, rng=rng)
    assert leaf_hoisted.render() == leaf.render()
    assert leaf_hoisted is not leaf


def test_p2_fitness_scaling_complexity_and_r2() -> None:
    """Validate calculate_rmse, calculate_r2, and P2 complexity-aware evaluate_fitness."""
    X = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0], [4.0, 8.0]], dtype=np.float64)
    y = 2.0 * X[:, 0] + 1.0

    exact_tree = ExpressionTree(
        OperatorNode("+", [OperatorNode("*", [ConstantNode(2.0), VariableNode(0)]), ConstantNode(1.0)])
    )
    fit_complex, rmse_exact = evaluate_fitness(
        exact_tree, X, y, lam=0.005, use_complexity=True
    )
    fit_no_complex, rmse_exact_2 = evaluate_fitness(
        exact_tree, X, y, lam=0.005, use_complexity=False
    )
    assert rmse_exact < 1e-12
    assert rmse_exact_2 < 1e-12
    assert math.isclose(fit_complex, 0.005 * exact_tree.size(), rel_tol=1e-9, abs_tol=1e-9)
    assert fit_no_complex < 1e-12

    # Invalid domain expression returns INVALID_FITNESS
    invalid_tree = ExpressionTree(OperatorNode("log", [ConstantNode(-1.0)]))
    assert calculate_rmse(invalid_tree, X, y) == INVALID_FITNESS
    assert evaluate_fitness(invalid_tree, X, y) == (INVALID_FITNESS, INVALID_FITNESS)

    # R^2 edge cases & score_predictions equivalence
    y_pred = evaluate(exact_tree, X)
    assert score_predictions(y_pred, y, exact_tree.size(), lam=0.005, use_complexity=True) == (
        fit_complex,
        rmse_exact,
    )
    assert score_predictions(y_pred, y, exact_tree.size(), lam=0.005, use_complexity=False) == (
        fit_no_complex,
        rmse_exact_2,
    )
    assert math.isclose(calculate_r2(y, y_pred), 1.0, abs_tol=1e-12)
    assert calculate_r2(y, np.array([1.0, np.nan, 3.0, 4.0])) == -1e12
    assert calculate_r2(np.ones(4), np.ones(4)) == 1.0
    assert calculate_r2(np.ones(4), np.zeros(4)) == -1e12


def test_p4_constant_optimization_recovers_linear_model_without_mutating_input() -> None:
    """Pending Constant Opt Test: 1.0*X_0 + 1.0 -> 3.0*X_0 + 2.0 without mutating input."""
    X = np.linspace(-1.0, 1.0, 60).reshape(-1, 1)
    y = 3.0 * X[:, 0] + 2.0

    tree = ExpressionTree(
        OperatorNode(
            "+",
            [OperatorNode("*", [ConstantNode(1.0), VariableNode(0)]), ConstantNode(1.0)],
        )
    )
    orig_render = tree.render()
    orig_rmse = calculate_rmse(tree, X, y)
    assert orig_rmse > 1.0

    # Evolutionary mode: Nelder-Mead only
    nm_tree = optimize_constants(tree, X, y, max_iterations=80, polish=False)
    nm_rmse = calculate_rmse(nm_tree, X, y)
    assert tree.render() == orig_render
    assert nm_tree is not tree
    assert nm_rmse < 1e-4

    # Also verify default max_iterations=40 improves dramatically
    nm40_tree = optimize_constants(tree, X, y, max_iterations=40, polish=False)
    assert calculate_rmse(nm40_tree, X, y) < 1e-3

    # Final polish mode: Powell + Nelder-Mead
    polished_tree = optimize_constants(tree, X, y, max_iterations=300, polish=True)
    polished_rmse = calculate_rmse(polished_tree, X, y)
    assert tree.render() == orig_render
    assert polished_tree is not tree
    assert polished_rmse < 1e-4

    # Zero-constant tree returns an independent copy immediately
    no_const = ExpressionTree(VariableNode(0))
    opt_no_const = optimize_constants(no_const, X, y, polish=True)
    assert opt_no_const is not no_const
    assert opt_no_const.render() == no_const.render()


def test_random_search_baseline_structure() -> None:
    """Verify random_search returns complete summary dictionary."""
    rng = np.random.default_rng(42)
    X_train = rng.uniform(1.0, 5.0, size=(50, 2))
    y_train = X_train[:, 0] + X_train[:, 1]
    X_val = rng.uniform(1.0, 5.0, size=(20, 2))
    y_val = X_val[:, 0] + X_val[:, 1]

    res = random_search(
        X_train, y_train, n_evaluations=25, max_depth=3, seed=42, X_val=X_val, y_val=y_val
    )
    expected_keys = {
        "best_tree",
        "best_fitness",
        "best_train_rmse",
        "best_val_rmse",
        "history",
        "n_evaluations",
        "total_repairs",
        "repair_breakdown",
        "runtime_sec",
    }
    assert expected_keys.issubset(res.keys())
    assert isinstance(res["best_tree"], ExpressionTree)
    assert res["n_evaluations"] == 25
    assert len(res["history"]) == 25
    assert res["total_repairs"] == 0
    assert res["best_val_rmse"] is not None
    assert res["runtime_sec"] >= 0.0
    # Plain RMSE ranking (no complexity penalty)
    expected_nrmse = res["best_train_rmse"] / (float(np.std(y_train)) + 1e-12)
    assert math.isclose(res["best_fitness"], expected_nrmse, rel_tol=1e-12, abs_tol=1e-12)

    # Checkpointed generation history matches run_vrc_gp plot alignment
    res_gen = random_search(
        X_train,
        y_train,
        n_evaluations=25,
        max_depth=3,
        seed=42,
        X_val=X_val,
        y_val=y_val,
        generations=5,
    )
    assert len(res_gen["history"]) == 5
    assert [entry["generation"] for entry in res_gen["history"]] == [0, 1, 2, 3, 4]
    assert res_gen["best_tree"].render() == res["best_tree"].render()
    assert res_gen["history"][-1]["best_fitness"] == res["best_fitness"]
    assert res_gen["history"][-1]["best_rmse"] == res["best_train_rmse"]


def test_run_vrc_gp_determinism_seed_42() -> None:
    """Verify run_vrc_gp produces bit-for-bit identical tree and history for seed=42."""
    data_rng = np.random.default_rng(0)
    X_train = data_rng.uniform(1.0, 4.0, size=(60, 2))
    y_train = X_train[:, 0] * X_train[:, 1]
    X_val = data_rng.uniform(1.0, 4.0, size=(20, 2))
    y_val = X_val[:, 0] * X_val[:, 1]

    cfg1 = config_for_method("vrc_gp", population_size=24, generations=10, seed=42)
    cfg2 = config_for_method("vrc_gp", population_size=24, generations=10, seed=42)

    res1 = run_vrc_gp(X_train, y_train, cfg1, X_val=X_val, y_val=y_val)
    res2 = run_vrc_gp(X_train, y_train, cfg2, X_val=X_val, y_val=y_val)

    assert res1["best_tree"].render() == res2["best_tree"].render()
    assert res1["history"] == res2["history"]
    assert res1["best_fitness"] == res2["best_fitness"]
    assert res1["best_train_rmse"] == res2["best_train_rmse"]
    assert res1["best_val_rmse"] == res2["best_val_rmse"]
    assert res1["n_evaluations"] == res2["n_evaluations"]
    assert res1["total_repairs"] == res2["total_repairs"]
    assert res1["repair_breakdown"] == res2["repair_breakdown"]


def test_ablation_configs_execute_and_respect_toggles() -> None:
    """Verify all 5 method presets execute cleanly and honor complexity/repair/const toggles."""
    data_rng = np.random.default_rng(11)
    X_train = data_rng.uniform(-2.0, 3.0, size=(50, 2))
    y_train = X_train[:, 0] + 2.0 * X_train[:, 1]

    plain_cfg = config_for_method("plain_gp", population_size=16, generations=6, seed=42)
    assert plain_cfg.max_depth == 3
    assert plain_cfg.use_complexity is False
    assert plain_cfg.use_repair is False
    assert plain_cfg.use_const_opt is False
    assert plain_cfg.point_mut_rate == 0.0
    assert plain_cfg.hoist_mut_rate == 0.0

    for method in (
        "vrc_gp",
        "plain_gp",
        "ablation_v1_no_complexity",
        "ablation_v2_no_repair",
        "ablation_v3_no_const_opt",
    ):
        cfg = config_for_method(method, population_size=16, generations=6, seed=42)
        res = run_vrc_gp(X_train, y_train, cfg)
        assert isinstance(res["best_tree"], ExpressionTree)
        assert len(res["history"]) == 6
        assert res["n_evaluations"] > 0
        if not cfg.use_repair:
            assert res["total_repairs"] == 0
            assert all(v == 0 for v in res["repair_breakdown"].values())

    # Specifically verify v1 disables complexity penalty in fitness vs RMSE/std
    v1_cfg = config_for_method("ablation_v1_no_complexity", population_size=16, generations=6, seed=42)
    v1_res = run_vrc_gp(X_train, y_train, v1_cfg)
    expected_nrmse = v1_res["best_train_rmse"] / (float(np.std(y_train)) + 1e-12)
    assert math.isclose(v1_res["best_fitness"], expected_nrmse, rel_tol=1e-9, abs_tol=1e-9)


def test_vrc_gp_equation_recovery_smoke() -> None:
    """Fast smoke test verifying VRC-GP recovers X_0 * X_1 (I.12.1 structure)."""
    data_rng = np.random.default_rng(42)
    X_train = data_rng.uniform(1.0, 5.0, size=(80, 2))
    y_train = X_train[:, 0] * X_train[:, 1]
    X_val = data_rng.uniform(1.0, 5.0, size=(30, 2))
    y_val = X_val[:, 0] * X_val[:, 1]

    cfg = config_for_method("vrc_gp", population_size=40, generations=20, seed=42)
    res = run_vrc_gp(X_train, y_train, cfg, X_val=X_val, y_val=y_val)
    assert res["best_train_rmse"] < 1e-3
    assert res["best_val_rmse"] is not None and res["best_val_rmse"] < 1e-3
    assert res["best_tree"].depth() <= cfg.max_depth


def test_no_forbidden_imports_or_test_leakage_in_src() -> None:
    """Verify src/vrc_gp has zero external SR/ML imports and zero test/ground-truth refs."""
    src_dir = Path(__file__).resolve().parents[1] / "src" / "vrc_gp"
    forbidden_tokens = [
        "deap",
        "pyswarms",
        "niapy",
        "gplearn",
        "pysr",
        "SRToolkit",
        "sklearn",
        "ground_truth.json",
        "test.npz",
    ]
    for py_file in src_dir.rglob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        for token in forbidden_tokens:
            assert token not in content, f"Forbidden token {token!r} found in {py_file}"
