"""Population initialization via Ramped Half-and-Half for VRC-GP."""

from __future__ import annotations

import numpy as np

from vrc_gp.expression.nodes import (
    ALL_OPERATORS,
    BINARY_OPERATORS,
    ConstantNode,
    Node,
    OperatorNode,
    VariableNode,
)
from vrc_gp.expression.tree import ExpressionTree


def _sample_terminal(
    n_variables: int,
    rng: np.random.Generator,
    const_prob: float,
    const_range: tuple[float, float],
) -> Node:
    """Sample a random terminal leaf node (ConstantNode or VariableNode)."""
    if rng.random() < const_prob:
        value = float(rng.uniform(const_range[0], const_range[1]))
        return ConstantNode(value)
    var_index = int(rng.integers(0, n_variables))
    return VariableNode(var_index)


def _generate_node(
    n_variables: int,
    current_depth: int,
    max_depth: int,
    method: str,
    rng: np.random.Generator,
    const_prob: float,
    const_range: tuple[float, float],
) -> Node:
    """Recursively construct an AST node respecting ``max_depth`` and ``method``."""
    if current_depth >= max_depth:
        return _sample_terminal(n_variables, rng, const_prob, const_range)

    if method == "full":
        choose_terminal = False
    else:
        # In "grow" mode, sample uniformly between operator set and terminal set.
        n_ops = len(ALL_OPERATORS)
        n_terms = n_variables + (1 if const_prob > 0.0 else 0)
        terminal_prob = n_terms / (n_ops + n_terms)
        choose_terminal = bool(rng.random() < terminal_prob)

    if choose_terminal:
        return _sample_terminal(n_variables, rng, const_prob, const_range)

    op = str(ALL_OPERATORS[int(rng.integers(0, len(ALL_OPERATORS)))])
    arity = 2 if op in BINARY_OPERATORS else 1
    children = [
        _generate_node(
            n_variables=n_variables,
            current_depth=current_depth + 1,
            max_depth=max_depth,
            method=method,
            rng=rng,
            const_prob=const_prob,
            const_range=const_range,
        )
        for _ in range(arity)
    ]
    return OperatorNode(op, children)


def generate_random_tree(
    n_variables: int,
    max_depth: int,
    method: str = "grow",
    rng: np.random.Generator | None = None,
    const_prob: float = 0.25,
    const_range: tuple[float, float] = (-5.0, 5.0),
) -> ExpressionTree:
    """Generate a single random expression tree using ``grow`` or ``full`` method."""
    if n_variables < 1:
        raise ValueError(f"n_variables must be >= 1, got {n_variables}")
    if max_depth < 0:
        raise ValueError(f"max_depth must be >= 0, got {max_depth}")
    if method not in ("grow", "full"):
        raise ValueError(f"method must be 'grow' or 'full', got {method!r}")
    if not (0.0 <= const_prob <= 1.0):
        raise ValueError(f"const_prob must be in [0.0, 1.0], got {const_prob}")
    if const_range[0] > const_range[1]:
        raise ValueError(f"Invalid const_range {const_range}")

    generator = rng if rng is not None else np.random.default_rng()
    root = _generate_node(
        n_variables=n_variables,
        current_depth=0,
        max_depth=max_depth,
        method=method,
        rng=generator,
        const_prob=const_prob,
        const_range=const_range,
    )
    return ExpressionTree(root)


def initialize_population(
    population_size: int,
    n_variables: int,
    max_depth: int = 4,
    rng: np.random.Generator | None = None,
    const_prob: float = 0.25,
) -> list[ExpressionTree]:
    """Initialize a GP population via Ramped Half-and-Half across ``[1, max_depth]``."""
    if population_size < 1:
        raise ValueError(f"population_size must be >= 1, got {population_size}")
    if n_variables < 1:
        raise ValueError(f"n_variables must be >= 1, got {n_variables}")
    if max_depth < 0:
        raise ValueError(f"max_depth must be >= 0, got {max_depth}")

    generator = rng if rng is not None else np.random.default_rng()
    if max_depth == 0:
        return [
            generate_random_tree(
                n_variables=n_variables,
                max_depth=0,
                method="full" if idx % 2 == 0 else "grow",
                rng=generator,
                const_prob=const_prob,
            )
            for idx in range(population_size)
        ]

    depths = list(range(1, max_depth + 1))
    population: list[ExpressionTree] = []
    for idx in range(population_size):
        depth_limit = depths[(idx // 2) % len(depths)]
        method = "full" if idx % 2 == 0 else "grow"
        population.append(
            generate_random_tree(
                n_variables=n_variables,
                max_depth=depth_limit,
                method=method,
                rng=generator,
                const_prob=const_prob,
            )
        )
    return population
