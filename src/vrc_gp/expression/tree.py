"""Expression tree container, traversal, rendering, and SymPy conversion."""

from __future__ import annotations

from typing import Any

from vrc_gp.expression.nodes import (
    BINARY_OPERATORS,
    ConstantNode,
    Node,
    OperatorNode,
    VariableNode,
)


class ExpressionTree:
    """Wrapper around a symbolic expression AST root ``Node``."""

    def __init__(self, root: Node) -> None:
        if not isinstance(root, Node):
            raise TypeError(
                f"ExpressionTree root must be a Node instance, got {type(root).__name__}"
            )
        self.root: Node = root

    def size(self) -> int:
        """Return total number of nodes in the tree."""
        return self.root.subtree_size()

    def depth(self) -> int:
        """Return tree depth (leaf = 0; root with 1 level of children = 1)."""
        return self.root.subtree_depth()

    def traverse(self) -> list[Node]:
        """Return all nodes in pre-order traversal, visiting each node once."""
        nodes: list[Node] = []
        stack: list[Node] = [self.root]
        while stack:
            node = stack.pop()
            nodes.append(node)
            if isinstance(node, OperatorNode):
                stack.extend(reversed(node.children))
        return nodes

    def copy(self) -> ExpressionTree:
        """Return a deep independent copy of this expression tree."""
        return ExpressionTree(self.root.copy())

    def constant_nodes(self) -> list[ConstantNode]:
        """Return references to all ``ConstantNode`` instances in pre-order."""
        return [node for node in self.traverse() if isinstance(node, ConstantNode)]

    def render(self) -> str:
        """Render the AST as a clean parenthesized infix string."""
        return _render_node(self.root)

    def to_sympy(self) -> Any:
        """Convert the AST to a SymPy symbolic expression."""
        import sympy as sp

        def _convert(node: Node) -> Any:
            if isinstance(node, ConstantNode):
                return sp.Float(node.value)
            if isinstance(node, VariableNode):
                return sp.Symbol(f"X_{node.index}")
            if isinstance(node, OperatorNode):
                op = node.operator
                if op == "+":
                    return _convert(node.children[0]) + _convert(node.children[1])
                if op == "-":
                    return _convert(node.children[0]) - _convert(node.children[1])
                if op == "*":
                    return _convert(node.children[0]) * _convert(node.children[1])
                if op == "/":
                    return _convert(node.children[0]) / _convert(node.children[1])
                if op == "square":
                    return _convert(node.children[0]) ** 2
                if op == "sqrt":
                    return sp.sqrt(_convert(node.children[0]))
                if op == "log":
                    return sp.log(_convert(node.children[0]))
            raise TypeError(f"Unsupported AST node type: {type(node).__name__}")

        return _convert(self.root)

    def __repr__(self) -> str:
        return f"ExpressionTree({self.render()})"


def _render_node(node: Node) -> str:
    """Recursively render an AST node to a parenthesized infix string."""
    if isinstance(node, ConstantNode):
        val = node.value
        if val < 0.0:
            return f"({val})"
        return f"{val}"
    if isinstance(node, VariableNode):
        return f"X_{node.index}"
    if isinstance(node, OperatorNode):
        op = node.operator
        if op in BINARY_OPERATORS:
            left_str = _render_node(node.children[0])
            right_str = _render_node(node.children[1])
            return f"({left_str} {op} {right_str})"
        child_str = _render_node(node.children[0])
        return f"{op}({child_str})"
    raise TypeError(f"Unsupported AST node type: {type(node).__name__}")
