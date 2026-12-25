"""Apply one bug rule to every place in the code where it fits."""

from __future__ import annotations

import ast
import copy
from collections.abc import Callable, Iterator

Rule = Callable[[ast.AST], ast.AST | None]


class _ChangeOne(ast.NodeTransformer):
    def __init__(self, rule: Rule, target: int) -> None:
        self.rule, self.target = rule, target
        self.position, self.changed = -1, False

    def visit(self, node: ast.AST) -> ast.AST:
        self.position += 1
        if self.position == self.target:
            new = self.rule(copy.deepcopy(node))  # A copy, so a rule may safely edit its node.
            if new is not None:
                self.changed = True
                return new
            return node
        return self.generic_visit(node)


def variants(code: str, rule: Rule) -> Iterator[str]:
    """Yield the code with exactly one change, once for every place where the rule applies."""
    original = ast.unparse(ast.parse(code))
    for target in range(sum(1 for _ in ast.walk(ast.parse(code)))):
        change = _ChangeOne(rule, target)
        tree = change.visit(ast.parse(code))
        if not change.changed:
            continue
        try:
            text = ast.unparse(ast.fix_missing_locations(tree))
            compile(text, "variant.py", "exec")
        except (SyntaxError, ValueError, TypeError, AttributeError):
            continue
        if text != original:
            yield text + "\n"
