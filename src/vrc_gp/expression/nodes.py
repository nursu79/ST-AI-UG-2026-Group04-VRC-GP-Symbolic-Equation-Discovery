"""Expression AST node definitions and structural validation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

BINARY_OPERATORS: tuple[str, ...] = ("+", "-", "*", "/")
UNARY_OPERATORS: tuple[str, ...] = ("square", "sqrt", "log")
ALL_OPERATORS: tuple[str, ...] = BINARY_OPERATORS + UNARY_OPERATORS


class Node(ABC):
    """Abstract base class for symbolic expression AST nodes."""

    @abstractmethod
    def copy(self) -> Node:
        """Return an independent deep copy of this subtree."""

    @abstractmethod
    def subtree_depth(self) -> int:
        """Return the depth of the subtree rooted at this node (leaf = 0)."""

    @abstractmethod
    def subtree_size(self) -> int:
        """Return the total number of nodes in the subtree rooted at this node."""


class ConstantNode(Node):
    """Leaf node representing a scalar floating-point constant."""

    def __init__(self, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
            raise TypeError(
                f"ConstantNode value must be a real number, got {type(value).__name__}"
            )
        self.value: float = float(value)

    def copy(self) -> ConstantNode:
        """Return an independent copy of this constant node."""
        return ConstantNode(self.value)

    def subtree_depth(self) -> int:
        """Return 0 because a constant is a leaf node."""
        return 0

    def subtree_size(self) -> int:
        """Return 1 for this single leaf node."""
        return 1

    def __repr__(self) -> str:
        return f"ConstantNode({self.value!r})"


class VariableNode(Node):
    """Leaf node referencing an input feature column ``X[:, index]``."""

    def __init__(self, index: int) -> None:
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise TypeError(
                f"VariableNode index must be an integer, got {type(index).__name__}"
            )
        idx = int(index)
        if idx < 0:
            raise ValueError(f"VariableNode index must be >= 0, got {idx}")
        self.index: int = idx

    def copy(self) -> VariableNode:
        """Return an independent copy of this variable node."""
        return VariableNode(self.index)

    def subtree_depth(self) -> int:
        """Return 0 because a variable is a leaf node."""
        return 0

    def subtree_size(self) -> int:
        """Return 1 for this single leaf node."""
        return 1

    def __repr__(self) -> str:
        return f"VariableNode({self.index})"


class OperatorNode(Node):
    """Internal AST node applying a unary or binary operator to child nodes."""

    def __init__(self, operator: str, children: Sequence[Node]) -> None:
        if not isinstance(operator, str) or operator not in ALL_OPERATORS:
            raise ValueError(
                f"Unsupported operator {operator!r}; expected one of {ALL_OPERATORS}"
            )
        if isinstance(children, (str, bytes)) or not isinstance(children, Sequence):
            raise TypeError("OperatorNode children must be a sequence of Node instances")
        child_list = list(children)
        for child in child_list:
            if not isinstance(child, Node):
                raise TypeError(
                    f"All OperatorNode children must be Node instances, got {type(child).__name__}"
                )

        expected_arity = 2 if operator in BINARY_OPERATORS else 1
        if len(child_list) != expected_arity:
            raise ValueError(
                f"Operator {operator!r} requires exactly {expected_arity} "
                f"child(ren), got {len(child_list)}"
            )

        self._operator: str = operator
        self.children: list[Node] = child_list

    @property
    def operator(self) -> str:
        """Operator symbol associated with this node."""
        return self._operator

    @operator.setter
    def operator(self, new_operator: str) -> None:
        """Update the operator symbol while enforcing arity compatibility."""
        if not isinstance(new_operator, str) or new_operator not in ALL_OPERATORS:
            raise ValueError(
                f"Unsupported operator {new_operator!r}; expected one of {ALL_OPERATORS}"
            )
        expected_arity = 2 if new_operator in BINARY_OPERATORS else 1
        if len(self.children) != expected_arity:
            raise ValueError(
                f"Cannot assign operator {new_operator!r} (arity {expected_arity}) "
                f"to node with {len(self.children)} child(ren)"
            )
        self._operator = new_operator

    def copy(self) -> OperatorNode:
        """Return an independent deep copy of this operator node and its children."""
        return OperatorNode(
            self._operator,
            [child.copy() for child in self.children],
        )

    def subtree_depth(self) -> int:
        """Return 1 plus the maximum depth among child subtrees."""
        return 1 + max(child.subtree_depth() for child in self.children)

    def subtree_size(self) -> int:
        """Return 1 plus the total size of all child subtrees."""
        return 1 + sum(child.subtree_size() for child in self.children)

    def __repr__(self) -> str:
        return f"OperatorNode({self._operator!r}, {self.children!r})"
