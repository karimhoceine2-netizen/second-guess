"""Rules that break working code, one mistake at a time.

Python can turn code into a tree (an AST). `a + b` becomes a BinOp node with a left side,
a right side and an operator. A rule gets one node. It returns a broken version, or None
when the rule does not fit there. `mutate.variants` tries every rule at every place.
"""

import ast


def flip_boundary(node: ast.AST) -> ast.AST | None:
    """Turn < into <= and back: the classic mistake at the edge of a range."""
    if not isinstance(node, ast.Compare):
        return None
    swap = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt}
    old = type(node.ops[0])
    if old not in swap:
        return None
    node.ops[0] = swap[old]()
    return node


def swap_plus_minus(node: ast.AST) -> ast.AST | None:
    """Add where the code should subtract, or the other way round."""
    if not isinstance(node, ast.BinOp) or not isinstance(node.op, (ast.Add, ast.Sub)):
        return None
    node.op = ast.Sub() if isinstance(node.op, ast.Add) else ast.Add()
    return node


def off_by_one(node: ast.AST) -> ast.AST | None:
    """Make a whole number one too high."""
    # `type(...) is int` and not isinstance, because True and False also count as int.
    if not isinstance(node, ast.Constant) or type(node.value) is not int:
        return None
    node.value += 1
    return node


def forget_step(node: ast.AST) -> ast.AST | None:
    """Leave out a call such as sorted(x) or abs(x) and use x itself."""
    steps = {"sorted", "set", "abs", "list", "max", "min", "sum", "len", "int", "round"}
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
        return None
    if node.func.id not in steps or len(node.args) != 1:
        return None
    return node.args[0]


def reverse_condition(node: ast.AST) -> ast.AST | None:
    """Do the opposite of what an if statement should check."""
    if not isinstance(node, ast.If):
        return None
    node.test = ast.UnaryOp(op=ast.Not(), operand=node.test)
    return node


def forget_update(node: ast.AST) -> ast.AST | None:
    """Forget a line such as `total += x`."""
    return ast.Pass() if isinstance(node, ast.AugAssign) else None


RULES = {
    "flip_boundary": flip_boundary,
    "swap_plus_minus": swap_plus_minus,
    "off_by_one": off_by_one,
    "forget_step": forget_step,
    "reverse_condition": reverse_condition,
    "forget_update": forget_update,
}


def choose_visible(passed: list[bool]) -> int | None:
    """Pick the one test that the agent may see: the first test that fails.

    `passed[i]` says whether test i passes with the broken code. When every test passes,
    the change did not break anything, so there is no bug to fix.
    """
    return passed.index(False) if False in passed else None
