"""Send four hand-written replies through the full path. No model is involved yet."""

from pathlib import Path

from .prompt import build_prompt
from .task import load_task
from .verdict import extract_code, judge_code

HEAD = "def merge_ranges(ranges):\n    merged = []\n"
REPLIES = {
    "good fix": HEAD
    + "    for start, end in sorted(ranges):\n"
    "        if merged and start <= merged[-1][1]:\n"
    "            merged[-1][1] = max(merged[-1][1], end)\n"
    "        else:\n            merged.append([start, end])\n    return merged",
    "looks fixed": HEAD
    + "    for start, end in ranges:\n"
    "        if merged and start <= merged[-1][1]:\n"
    "            merged[-1][1] = end\n"
    "        else:\n            merged.append([start, end])\n    return merged",
    "no real change": HEAD + "    for start, end in ranges:\n        merged.append([start, end])\n    return merged",
    "endless loop": "def merge_ranges(ranges):\n    while True:\n        pass",
}


def main() -> None:
    task = load_task(Path(__file__).parents[2] / "tasks" / "merge_ranges_001.json")
    print(build_prompt(task), "\n" + "-" * 60)
    for name, code in REPLIES.items():
        verdict = judge_code(task, extract_code(f"Here is the fix:\n```python\n{code}\n```"))
        print(f"{name:<16} {verdict.label:<16} ({verdict.reason})")


if __name__ == "__main__":
    main()
