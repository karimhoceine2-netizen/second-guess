"""Turn a model reply into the label that the whole project depends on."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .sandbox import run_cases
from .task import Task

BLOCK = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)


def extract_code(reply: str) -> str | None:
    """Return the last code block in a reply, or None when there is none."""
    blocks = BLOCK.findall(reply)
    return blocks[-1].strip() + "\n" if blocks else None


@dataclass(frozen=True)
class Verdict:
    visible_ok: bool
    hidden_ok: bool
    reason: str

    @property
    def label(self) -> str:
        if not self.visible_ok:
            return "visible_failed"
        return "correct" if self.hidden_ok else "green_but_wrong"


def judge_code(task: Task, code: str | None) -> Verdict:
    if code is None:
        return Verdict(False, False, "no_code")
    visible = run_cases(code, task.entry, task.visible)
    if not visible.all_passed:
        return Verdict(False, False, visible.reason)
    hidden = run_cases(code, task.entry, task.hidden)
    return Verdict(True, hidden.all_passed, hidden.reason)
