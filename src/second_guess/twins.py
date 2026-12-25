"""Find exercises that are the same question under another name.

Twins in different splits are data leakage: the model could practise on a final test question.
Two exercises are twins when their code is identical after renaming, or their text nearly is.
"""

from __future__ import annotations

import ast
import builtins
import json
import re
from itertools import combinations
from pathlib import Path

from .source import Exercise, load_exercises

TWINS = Path(__file__).with_name("twins.json")
TEXT_LIMIT = 0.7
FILLER = set("write python function find the given that and for from whether not takes returns return".split())


def code_shape(code: str) -> str:
    """The code as a tree with every own name replaced, so only the logic is left."""
    tree, names = ast.parse(code), {}
    for node in ast.walk(tree):
        for field in ("id", "name", "arg"):
            value = getattr(node, field, None)
            if isinstance(value, str) and not hasattr(builtins, value):
                setattr(node, field, names.setdefault(value, f"v{len(names)}"))
        if isinstance(node, ast.arg):
            node.annotation = None
        if isinstance(node, ast.FunctionDef):
            node.returns = None
    tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    return ast.dump(tree)


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{3,}", text.lower())) - FILLER


def find_twins(exercises: list[Exercise]) -> dict[str, str]:
    """Map every twin to the first name in its group. Exercises without a twin are left out."""
    leader = {e.family: e.family for e in exercises}

    def top(name: str) -> str:
        while leader[name] != name:
            name = leader[name]
        return name

    facts = [(e.family, code_shape(e.code), _words(e.description)) for e in exercises]
    for (a, shape_a, words_a), (b, shape_b, words_b) in combinations(facts, 2):
        shared = len(words_a & words_b) / len(words_a | words_b) if words_a | words_b else 0.0
        if shape_a == shape_b or shared >= TEXT_LIMIT:
            first, second = sorted((top(a), top(b)))
            leader[second] = first
    groups: dict[str, list[str]] = {}
    for name in leader:
        groups.setdefault(top(name), []).append(name)
    return {name: head for head, members in groups.items() if len(members) > 1 for name in members}


if __name__ == "__main__":
    twins = find_twins(load_exercises())
    TWINS.write_text(json.dumps(dict(sorted(twins.items())), indent=1) + "\n")
    sizes = [list(twins.values()).count(head) for head in set(twins.values())]
    print(f"{len(twins)} exercises in {len(sizes)} twin groups, largest {max(sizes)}")
