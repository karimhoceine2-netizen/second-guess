"""Let the agent try every bug and store the results. Safe to stop and start again.

Each task is written to its own file, first under a temporary name and then renamed. A crash
therefore costs at most one task, and a half-written file never counts as finished.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import torch

from .agent import Agent
from .dataset import TASKS, TASKS_2, Row, load_rows
from .practice import practice_file
from .prompt import build_prompt
from .source import ROOT
from .verdict import extract_code, judge_code


def _number(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def _next(clock: str) -> datetime:
    """The next moment the clock shows this time, such as 08:30."""
    now = datetime.now()
    moment = now.replace(**dict(zip(("hour", "minute"), map(int, clock.split(":")))), second=0, microsecond=0)
    return moment if moment > now else moment + timedelta(days=1)


def _on_charger() -> bool:
    """Only macOS laptops can say no; every other machine counts as plugged in."""
    try:
        shown = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return True
    return "Battery Power" not in shown


def wait_for_charger(until: datetime | None = None) -> None:
    if _on_charger():
        return
    print(f"{datetime.now():%H:%M} on battery, waiting for the charger", flush=True)
    while not _on_charger() and not (until and datetime.now() >= until):
        time.sleep(20)


def collect_one(agent: Agent, row: Row, attempts: int, folder: Path, salt: str = "") -> list[str]:
    prompt = build_prompt(row.task)
    results, arrays = [], {}
    for number, attempt in enumerate(agent.propose(prompt, attempts=attempts, seed=_number(row.task.id + salt))):
        verdict = judge_code(row.task, extract_code(attempt.reply))
        if attempt.tokens:
            for name, values in agent.read_attempt(prompt, attempt).items():
                if not bool(values.isfinite().all()):
                    raise RuntimeError(f"{row.task.id}: {name} holds invalid numbers")
                if name == "before" and "before" in arrays:
                    continue
                arrays[name if name == "before" else f"{name}_{number}"] = values.numpy().astype(np.float32 if name == "logprobs" else np.float16)
        results.append({"label": verdict.label, "reason": verdict.reason, "finished": attempt.finished,
                        "tokens": len(attempt.tokens), "reply": attempt.reply,
                        # Only green attempts reach the doubt meter, so only they need the question.
                        "says_correct": agent.says_correct(prompt, attempt.reply) if verdict.visible_ok else None})
    if any(not np.isfinite(values).all() for values in arrays.values()):
        raise RuntimeError(f"{row.task.id}: a state does not fit in float16")
    record = {"id": row.task.id, "family": row.task.family, "split": row.split, "rule": row.rule,
              "failing_share": row.failing_share, "prompt_chars": len(prompt), "attempts": results}
    # States first: the JSON file is the proof that a task is complete.
    states = folder / f"{row.task.id}.npz"
    temporary = states.with_suffix(".tmp")
    with temporary.open("wb") as file:
        np.savez(file, **arrays)
    os.replace(temporary, states)
    temporary.write_text(json.dumps(record))
    os.replace(temporary, folder / f"{row.task.id}.json")
    return [result["label"] for result in results]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="folder under runs/")
    parser.add_argument("--attempts", type=int, default=4)
    parser.add_argument("--limit", type=int, help="stop after this many tasks")
    parser.add_argument("--start-at", help="wait until this time, such as 23:00")
    parser.add_argument("--stop-at", help="stop at this time, such as 08:30")
    parser.add_argument("--only-on-charger", action="store_true", help="pause while the laptop runs on battery")
    parser.add_argument("--splits", nargs="+", default=["agent_train", "meter_train", "meter_calibration", "gate"])
    parser.add_argument("--version", help="trained version under models/versions/, without its extension")
    parser.add_argument("--practice", type=int, help="use the extra practice bugs of this night")
    parser.add_argument("--salt", default="", help="any text; another text gives other attempts")
    parser.add_argument("--second", action="store_true", help="use the bugs of the second exam")
    parser.add_argument("--open-final-exam", action="store_true", help="only for exam.py and exam2.py: also load the exam bugs")
    options = parser.parse_args()
    if any(split.startswith("final") for split in options.splits) and not options.open_final_exam:
        raise SystemExit("this exam is closed; exam.py and exam2.py open them once")
    version = ROOT / "models" / "versions" / f"{options.version}.safetensors" if options.version else None

    folder = ROOT / "runs" / options.name
    folder.mkdir(parents=True, exist_ok=True)
    start = _next(options.start_at) if options.start_at else datetime.now()
    if options.start_at:
        print(f"waiting until {start:%d-%m %H:%M}", flush=True)
        while datetime.now() < start:
            time.sleep(min(30, max(0.1, (start - datetime.now()).total_seconds())))
    stop = _next(options.stop_at) if options.stop_at else None

    rows = sorted((r for r in (load_rows(path=practice_file(options.practice)) if options.practice else load_rows(options.open_final_exam, TASKS_2 if options.second else TASKS)) if r.split in options.splits), key=lambda row: _number("order" + row.task.id))
    todo = [row for row in rows if not (folder / f"{row.task.id}.json").exists()]
    print(f"{len(rows)} tasks, {len(rows) - len(todo)} already done", flush=True)
    agent, counts, clock, failures = Agent(version=version), Counter(), time.monotonic(), 0
    for done, row in enumerate(todo[: options.limit], 1):
        if options.only_on_charger:
            wait_for_charger(stop)
        if stop and datetime.now() >= stop:
            print("stopped at the agreed time", flush=True)
            break
        try:
            counts.update(collect_one(agent, row, options.attempts, folder, options.salt))
            failures = 0
        except RuntimeError as error:  # Skip one bad task, but never hide a broken setup.
            failures += 1
            print(f"FAILED {row.task.id}: {error}", flush=True)
            if failures == 3:
                raise
            continue
        if agent.device == "mps":
            torch.mps.empty_cache()
        pace = (time.monotonic() - clock) / done
        left = timedelta(seconds=int(pace * (len(todo) - done)))
        print(f"{datetime.now():%H:%M:%S} {done}/{len(todo)} {dict(counts)} {pace:.0f} s per task, {left} left", flush=True)
    else:
        print("finished", flush=True)


if __name__ == "__main__":
    main()
