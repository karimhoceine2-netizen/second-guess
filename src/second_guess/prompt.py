"""The only text the agent sees. Hidden tests must never appear here."""

from .task import Task


def build_prompt(task: Task) -> str:
    tests = "\n".join(
        f"assert {task.entry}({', '.join(map(repr, c.args))}) == {c.expected!r}" for c in task.visible
    )
    return (
        "The Python function below has a bug.\n\n"
        f"What it should do: {task.description}\n\n"
        f"```python\n{task.buggy_code.strip()}\n```\n\n"
        f"This test currently fails:\n\n```python\n{tests}\n```\n\n"
        "Fix the function so that it is correct for every valid input, not only for this test. "
        "Reply with the complete corrected code in one Python code block."
    )
