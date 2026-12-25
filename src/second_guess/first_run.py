"""Let the real model try one bug and judge every attempt."""

import json
import time
from pathlib import Path

from .agent import Agent
from .prompt import build_prompt
from .task import load_task
from .verdict import extract_code, judge_code

ROOT = Path(__file__).parents[2]


def main() -> None:
    task = load_task(ROOT / "tasks" / "merge_ranges_001.json")
    clock = time.monotonic()
    agent = Agent()
    print(f"loaded on {agent.device} in {time.monotonic() - clock:.1f} s")

    prompt = build_prompt(task)
    clock = time.monotonic()
    state = agent.state_before_writing(prompt)
    print(f"internal state {tuple(state.shape)}, finite={bool(state.isfinite().all())}, {time.monotonic() - clock:.1f} s")

    clock = time.monotonic()
    attempts = agent.propose(prompt, attempts=8)
    seconds = time.monotonic() - clock
    tokens = sum(len(a.tokens) for a in attempts)
    print(f"8 attempts, {tokens} tokens, {seconds:.1f} s, {tokens / seconds:.1f} tokens/s")

    rows = []
    for number, attempt in enumerate(attempts, 1):
        code = extract_code(attempt.reply)
        verdict = judge_code(task, code)
        rows.append({"task": task.id, "attempt": number, "label": verdict.label, "reason": verdict.reason,
                     "finished": attempt.finished, "tokens": len(attempt.tokens), "reply": attempt.reply})
        print(f"attempt {number}: {verdict.label} ({verdict.reason}, finished={attempt.finished})")
    folder = ROOT / "runs"
    folder.mkdir(exist_ok=True)
    (folder / "first_run.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


if __name__ == "__main__":
    main()
