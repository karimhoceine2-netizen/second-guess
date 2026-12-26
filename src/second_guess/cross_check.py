"""Let fixes check each other, and ask one short question when they disagree.

A green test shows that a fix is right once. Here the computer makes up more inputs from the one
visible test and runs every green fix on them. No answers are needed: when two fixes disagree, at
least one is wrong. There are two kinds of input, because each finds other mistakes:

- look-alikes keep what the example promises, such as sorted, positive or not empty;
- wild ones break those promises on purpose, to reach the edges.

All agree: approved, without a human. Otherwise a human gets one question about the input where the
fixes differ most, such as "is 02-31-2000 a real date?". That answer removes the wrong fixes. When
the rest agree they are approved, and otherwise a human reads the code.

Asking a human about one input to choose between programs is not new, see TiCoder
(https://arxiv.org/abs/2208.05950).
"""

from __future__ import annotations

import random
from ast import literal_eval
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from .sandbox import run_values
from .task import Task

INPUTS = 120  # Of each kind.
NEEDED = 3  # Fewer fixes that agree than this say too little.
MAX_LENGTH = 3000


def _numbers(value) -> list[int]:
    if type(value) is int:
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    return [number for item in value for number in _numbers(item)] if isinstance(value, (list, tuple)) else []


class LookAlike:
    """Changes one argument, but keeps what the example promises.

    Correct fixes may differ on input that is not allowed, such as an empty list or a zero where
    only positive numbers make sense. So positive stays positive, sorted stays sorted, filled stays
    filled, a table keeps its shape and a letter stays the same kind of letter.
    """

    def __init__(self, example, dice: random.Random) -> None:
        self.dice, numbers = dice, _numbers(example)
        self.lowest = min(numbers) if numbers and min(numbers) in (0, 1) else 1 if numbers and min(numbers) > 0 else None
        self.only_bits = len(numbers) > 2 and set(numbers) <= {0, 1}

    def number(self, value: int) -> int:
        dice = self.dice
        if self.only_bits:
            return dice.randrange(2)
        size = abs(value)
        new = dice.choice([value, value + 1, value - 1, 1, 2, value * 2, size // 2, dice.randint(1, max(3, size * 2)),
                           dice.randint(1, 12), 0, -value])
        return new if self.lowest is None or new >= self.lowest else max(self.lowest, size)

    def text(self, text: str) -> str:
        dice = self.dice
        if not text:
            return text
        if " " in text.strip():
            return " ".join(self.items(text.split(" "), self.text))
        spot, action = dice.randrange(len(text)), dice.randrange(6)
        if not text.isalnum() or action < 2:  # A date or a time keeps its form.
            return text[:spot] + self.letter(text, text[spot]) + text[spot + 1:]
        if action == 2 and len(text) > 1:
            return text[:spot] + text[spot + 1:]
        if action == 3:
            return text[:spot] + text[spot] + text[spot:]
        if action == 4:
            return text[: spot + 1]
        return "".join(dice.sample(text, len(text)))

    def letter(self, text: str, old: str) -> str:
        dice, own = self.dice, [c for c in text if c.isalnum()]
        if not old.isalnum():
            return old
        if len(own) > 3 and len(set(own)) <= 3:
            return dice.choice(own)  # Such as "0110" or "LLR": no other letters.
        if old.isdigit():
            return str(dice.randrange(10))
        new = chr(97 + dice.randrange(26))
        return new.upper() if old.isupper() else new

    def items(self, items: list, change) -> list:
        """Change some items, and sometimes the length. A filled list never becomes empty."""
        dice, action = self.dice, self.dice.randrange(6)
        items = [change(item) if dice.random() < 0.5 else item for item in items]
        if len(items) > 1 and action == 1:
            items.pop(dice.randrange(len(items)))
        elif items and action == 2:
            items.append(change(dice.choice(items)))
        elif action == 3:
            dice.shuffle(items)
        elif len(items) > 1 and action == 4:
            items = items[: dice.randrange(1, len(items) + 1)]
        return items

    def sequence(self, value: list | tuple) -> list | tuple:
        widths = {len(row) if isinstance(row, (list, tuple)) else -1 for row in value}
        if len(value) > 1 and len(widths) == 1 and -1 not in widths:  # A table.
            rows = [type(row)(self.value(cell) if self.dice.random() < 0.5 else cell for cell in row) for row in value]
            if widths != {len(value)} and self.dice.random() < 0.3:
                rows.pop()
            return type(value)(rows)
        kinds = {type(item) for item in value}
        if len(kinds) > 1:  # Such as (name, age): every place has its own meaning.
            return type(value)(self.value(item) if self.dice.random() < 0.5 else item for item in value)
        items = self.items(list(value), self.value)
        if len(value) > 2 and kinds <= {int, float, str}:
            if list(value) == sorted(value):
                items.sort()
            elif list(value) == sorted(value, reverse=True):
                items.sort(reverse=True)
        return type(value)(items)

    def value(self, value):
        dice = self.dice
        if isinstance(value, bool):
            return dice.random() < 0.5
        if isinstance(value, int):
            return self.number(value)
        if isinstance(value, float):
            return dice.choice([value, value + 1, value / 2, float(round(value)), value * 2, 0.5])
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, (list, tuple)):
            return self.sequence(value)
        if isinstance(value, dict):
            return {key: self.value(item) if dice.random() < 0.6 else item for key, item in value.items()}
        return value


def new_arguments(example: tuple, dice: random.Random) -> tuple:
    """Change every argument, but keep lengths that belong together."""
    new = [LookAlike(value, dice).value(value) for value in example]
    lists = [i for i, value in enumerate(example) if isinstance(value, (list, tuple, str)) and len(value) > 1]
    for i in lists:
        for j in lists:
            if i < j and type(example[i]) is type(example[j]) and len(example[i]) == len(example[j]):
                size = min(len(new[i]), len(new[j]))
                new[i], new[j] = new[i][:size], new[j][:size]
    for i, value in enumerate(example):
        for j in lists:
            if type(value) is int and value > 2 and value == len(example[j]):
                new[i] = len(new[j])
    return tuple(new)


def wild(value, dice: random.Random, deep: bool = False):
    """Change anything, without caring whether the input still makes sense."""
    if isinstance(value, bool):
        return dice.random() < 0.5
    if isinstance(value, int):
        if value < 0:
            return dice.choice([value, value + 1, value - 1, 0, 1, -value, value * 2])
        return dice.choice([value, value + 1, value - 1, 0, 1, 2, value * 2, value // 2,
                            dice.randint(0, max(3, value * 2)), dice.randint(1, 12)])
    if isinstance(value, float):
        return dice.choice([value, value + 1, value / 2, float(round(value)), value * 2, 0.5])
    if isinstance(value, str):
        return _wild_text(value, dice)
    if isinstance(value, (list, tuple)):
        items = [wild(item, dice, True) if dice.random() < 0.5 else item for item in value]
        action = dice.randrange(6)
        if items and action == 1:
            items.pop(dice.randrange(len(items)))
        elif items and action == 2:
            items.append(wild(dice.choice(items), dice, True))
        elif action == 3:
            dice.shuffle(items)
        elif items and action == 4 and (deep or isinstance(value, list)):
            items = items[: dice.randrange(len(items) + 1)]
        return type(value)(items)
    if isinstance(value, dict):
        return {key: wild(item, dice, True) if dice.random() < 0.6 else item
                for key, item in value.items() if dice.random() < 0.85}
    return value


def _wild_text(text: str, dice: random.Random) -> str:
    if not text:
        return dice.choice(["", "a", "ab"])
    spot, action = dice.randrange(len(text)), dice.randrange(7)
    if action == 0:
        return text
    if action == 1:
        return text[:spot] + text[spot + 1:]
    if action == 2:
        return text[:spot] + text[spot] + text[spot:]
    if action == 3:
        return text[::-1]
    if action == 4:
        return text[:spot]
    if action == 5:
        return "".join(dice.sample(text, len(text)))
    old = text[spot]
    if old.isdigit():
        new = str(dice.randrange(10))
    elif old.isalpha():
        new = dice.choice([old.swapcase(), chr(97 + dice.randrange(26)), dice.choice(text)])
    else:
        new = dice.choice(text)
    return text[:spot] + new + text[spot + 1:]


def _collect(task: Task, count: int, change: Callable[[tuple, random.Random], tuple], salt: str) -> list[str]:
    dice, seen = random.Random(task.id + salt), {}
    for _ in range(count * 12):
        text = repr(change(dice.choice(task.visible).args, dice))
        if len(text) < MAX_LENGTH:
            seen.setdefault(text)
        if len(seen) == count:
            break
    return list(seen)


def make_inputs(task: Task, count: int = INPUTS) -> tuple[list[str], int]:
    """New inputs, made only from the visible test, and how many of them are look-alikes (they come first)."""
    similar = _collect(task, count, new_arguments, "")
    broken = _collect(task, count, lambda example, dice: tuple(wild(value, dice) for value in example), " wild")
    return similar + [text for text in broken if text not in set(similar)], len(similar)


def _tidy(answer: str) -> str:
    """Hide rounding noise, so 0.30000000000000004 and 0.3 count as the same answer."""
    def clean(value):
        if isinstance(value, float):
            return round(value, 6)
        if isinstance(value, (list, tuple)):
            return type(value)(map(clean, value))
        return value

    try:
        return repr(clean(literal_eval(answer)))
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return answer


def answers_of(code: str, task: Task, inputs: list[str]) -> list[str]:
    return [_tidy(answer) for answer in run_values(code, task.entry, inputs)]


@dataclass(frozen=True)
class Decision:
    how: str  # "agreed": nobody needed. "asked": one short question was enough. "human": someone reads the code.
    chosen: int | None = None  # number of the approved fix
    question: str | None = None  # the input that a human is asked about


def best_question(answers: list[list[str]], similar: int) -> int | None:
    """The input that splits the fixes most evenly. Look-alikes first, because a human can answer those."""
    options = []
    for place, given in enumerate(zip(*answers)):
        counts = Counter(given)
        if len(counts) > 1:
            options.append((place >= similar, max(counts.values()), place))
    return min(options)[2] if options else None


def decide(answers: list[list[str]], inputs: list[str], similar: int, ask: Callable[[str], str | None]) -> Decision:
    """`answers` holds one list per green fix. `ask` returns the right answer to one input, or None when it is not allowed."""
    if len(answers) < NEEDED:
        return Decision("human")
    place = best_question(answers, similar)
    if place is None:
        return Decision("agreed", 0)
    right = ask(inputs[place])
    # Is this input not allowed? Then differing on it is no mistake, so everyone stays and it is ignored.
    left = [number for number, given in enumerate(answers) if right is None or given[place] == right]
    rest = [answers[number][:place] + answers[number][place + 1:] for number in left]
    if len(left) < NEEDED or best_question(rest, similar) is not None:
        return Decision("human", question=inputs[place])
    return Decision("asked", left[0], inputs[place])


def cross_check(task: Task, green: list[str], ask: Callable[[str], str | None]) -> Decision:
    """`green` holds the code of every fix that passes the visible test. The hidden tests are never read."""
    inputs, similar = make_inputs(task)
    return decide([answers_of(code, task, inputs) for code in green], inputs, similar, ask)
