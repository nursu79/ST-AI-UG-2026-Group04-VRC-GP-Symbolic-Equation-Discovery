"""Tree path utilities and genetic variation operators for VRC-GP."""

from __future__ import annotations

import numpy as np

from vrc_gp.expression.nodes import (
    BINARY_OPERATORS,
    UNARY_OPERATORS,
    ConstantNode,
    Node,
    OperatorNode,
    VariableNode,
)
from vrc_gp.expression.tree import ExpressionTree
from vrc_gp.gp.initialization import generate_random_tree


def _resolve_node_ref(root: Node, path: tuple[int, ...]) -> Node:
    """Return a live reference to the node at ``path`` starting from ``root``."""
    current: Node = root
    for step in path:
        if not isinstance(current, OperatorNode):
            raise ValueError(f"Path {path} descends through leaf node {type(current).__name__}")
        if step < 0 or step >= len(current.children):
            raise IndexError(
                f"Child index {step} out of bounds for operator {current.operator!r} "
                f"with {len(current.children)} child(ren)"
            )
        current = current.children[step]
    return current


def get_node_paths(tree: ExpressionTree) -> list[tuple[int, ...]]:
    """Return all node paths in pre-order traversal as index tuples."""
    paths: list[tuple[int, ...]] = []

    def _visit(node: Node, prefix: tuple[int, ...]) -> None:
        paths.append(prefix)
        if isinstance(node, OperatorNode):
            for idx, child in enumerate(node.children):
                _visit(child, prefix + (idx,))

    _visit(tree.root, ())
    return paths


def get_subtree(tree: ExpressionTree, path: tuple[int, ...]) -> Node:
    """Return an independent deep copy of the subtree at ``path``."""
    return _resolve_node_ref(tree.root, path).copy()


def replace_subtree(
    tree: ExpressionTree,
    path: tuple[int, ...],
    new_subtree: Node | ExpressionTree,
) -> ExpressionTree:
    """Return a new ``ExpressionTree`` with ``path`` replaced by a copy of ``new_subtree``."""
    replacement = (
        new_subtree.root.copy()
        if isinstance(new_subtree, ExpressionTree)
        else new_subtree.copy()
    )
    working = tree.copy()
    if len(path) == 0:
        return ExpressionTree(replacement)

    parent = _resolve_node_ref(working.root, path[:-1])
    if not isinstance(parent, OperatorNode):
        raise ValueError(f"Parent at path {path[:-1]} is not an OperatorNode")
    child_idx = path[-1]
    if child_idx < 0 or child_idx >= len(parent.children):
        raise IndexError(f"Child index {child_idx} out of bounds for path {path}")
    parent.children[child_idx] = replacement
    return working


def crossover(
    parent1: ExpressionTree,
    parent2: ExpressionTree,
    max_depth: int = 4,
    rng: np.random.Generator | None = None,
) -> tuple[ExpressionTree, ExpressionTree]:
    """Swap random subtrees between copies of two parents, enforcing ``max_depth``."""
    if max_depth < 0:
        raise ValueError(f"max_depth must be >= 0, got {max_depth}")

    generator = rng if rng is not None else np.random.default_rng()
    p1_copy = parent1.copy()
    p2_copy = parent2.copy()

    paths1 = get_node_paths(p1_copy)
    paths2 = get_node_paths(p2_copy)
    path1 = paths1[int(generator.integers(0, len(paths1)))]
    path2 = paths2[int(generator.integers(0, len(paths2)))]

    sub1 = get_subtree(p1_copy, path1)
    sub2 = get_subtree(p2_copy, path2)

    child1 = replace_subtree(p1_copy, path1, sub2)
    child2 = replace_subtree(p2_copy, path2, sub1)

    if child1.depth() > max_depth:
        child1 = parent1.copy()
    if child2.depth() > max_depth:
        child2 = parent2.copy()

    return child1, child2


def mutate_subtree(
    tree: ExpressionTree,
    n_variables: int,
    max_depth: int = 4,
    rng: np.random.Generator | None = None,
) -> ExpressionTree:
    """Replace a random node with a freshly grown subtree within remaining depth."""
    if n_variables < 1:
        raise ValueError(f"n_variables must be >= 1, got {n_variables}")
    if max_depth < 0:
        raise ValueError(f"max_depth must be >= 0, got {max_depth}")

    generator = rng if rng is not None else np.random.default_rng()
    paths = get_node_paths(tree)
    target_path = paths[int(generator.integers(0, len(paths)))]
    remaining_depth = max(0, max_depth - len(target_path))

    fresh_tree = generate_random_tree(
        n_variables=n_variables,
        max_depth=remaining_depth,
        method="grow",
        rng=generator,
    )
    mutated = replace_subtree(tree, target_path, fresh_tree.root)
    if mutated.depth() > max_depth:
        return tree.copy()
    return mutated


def mutate_point(
    tree: ExpressionTree,
    n_variables: int,
    rng: np.random.Generator | None = None,
) -> ExpressionTree:
    """Mutate a single randomly chosen node in-place on a deep copy of ``tree``."""
    if n_variables < 1:
        raise ValueError(f"n_variables must be >= 1, got {n_variables}")

    generator = rng if rng is not None else np.random.default_rng()
    working = tree.copy()
    paths = get_node_paths(working)
    target_path = paths[int(generator.integers(0, len(paths)))]
    target_node = _resolve_node_ref(working.root, target_path)

    if isinstance(target_node, OperatorNode):
        pool = (
            BINARY_OPERATORS
            if target_node.operator in BINARY_OPERATORS
            else UNARY_OPERATORS
        )
        alternatives = [op for op in pool if op != target_node.operator]
        target_node.operator = alternatives[int(generator.integers(0, len(alternatives)))]
        return working

    if isinstance(target_node, VariableNode):
        if n_variables > 1:
            alternatives = [idx for idx in range(n_variables) if idx != target_node.index]
            target_node.index = alternatives[int(generator.integers(0, len(alternatives)))]
            return working
        replacement = ConstantNode(float(generator.uniform(-5.0, 5.0)))
        return replace_subtree(working, target_path, replacement)

    if isinstance(target_node, ConstantNode):
        target_node.value = float(target_node.value + generator.normal(0.0, 0.5))
        return working

    raise TypeError(f"Unsupported AST node type: {type(target_node).__name__}")


def mutate_hoist(
    tree: ExpressionTree,
    rng: np.random.Generator | None = None,
) -> ExpressionTree:
    """Replace a random ``OperatorNode`` with one of its proper subtrees to reduce bloat."""
    generator = rng if rng is not None else np.random.default_rng()
    working = tree.copy()
    all_paths = get_node_paths(working)
    op_paths = [
        path
        for path in all_paths
        if isinstance(_resolve_node_ref(working.root, path), OperatorNode)
    ]
    if not op_paths:
        return working

    chosen_op_path = op_paths[int(generator.integers(0, len(op_paths)))]
    descendant_paths = [
        path
        for path in all_paths
        if len(path) > len(chosen_op_path) and path[: len(chosen_op_path)] == chosen_op_path
    ]
    chosen_sub_path = descendant_paths[int(generator.integers(0, len(descendant_paths)))]
    subtree = get_subtree(working, chosen_sub_path)
    return replace_subtree(working, chosen_op_path, subtree)
