"""One learning night: practise, train a challenger, test it, and promote it only when the gate says yes.

Every finished step leaves a file behind, so after a crash the night continues where it stopped.
The current version changes in one single move at the very end.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from . import gate
from .source import ROOT


def state(home: Path = ROOT) -> dict:
    path = home / "runs" / "versions.json"
    return json.loads(path.read_text()) if path.exists() else {"current": "base", "history": []}


def _save(home: Path, new: dict) -> None:
    path = home / "runs" / "versions.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(new, indent=1))
    temporary.replace(path)


def _call(module: str, *words: str) -> None:
    subprocess.run([sys.executable, "-W", "ignore", "-m", f"second_guess.{module}", *words], check=True)


def learn_step(runs: list[str], out: str) -> None:
    _call("learn", *runs, "--out", out, "--only-on-charger")


def collect_step(out: str, version: str, splits: list[str], practice: int | None = None) -> None:
    """Practice nights use new bugs. At the gate both versions get the same bugs and the same dice."""
    words = [] if version == "base" else ["--version", version]
    words += ["--practice", str(practice)] if practice else []
    _call("collect", out, *words, "--only-on-charger", "--splits", *splits)


def run(name: str, home: Path = ROOT, learn: Callable = learn_step, collect: Callable = collect_step) -> dict:
    now = state(home)
    for past in now["history"]:
        if past["name"] == name:
            return past
    if len(now["history"]) >= gate.NIGHTS:
        raise SystemExit("all planned challengers are used up; more tries would make a lucky win too likely")
    current = now["current"]
    if not (home / "models" / "versions" / f"{name}.safetensors").exists():
        # New bugs for the current version first. Without them every night would teach the same lesson.
        collect(f"{name}_lessons", current, ["agent_train"], len(now["history"]) + 1)
        learn(["base", *(f"{past['name']}_lessons" for past in now["history"]), f"{name}_lessons"], name)
    collect(name, name, ["gate"])
    verdict = gate.judge(gate.read(home / "runs" / current), gate.read(home / "runs" / name))
    entry = {"name": name, "against": current, **verdict}
    _save(home, {"current": name if verdict["ships"] else current, "history": [*now["history"], entry]})
    return entry


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", help="name of the challenger, such as night1")
    print(json.dumps(run(parser.parse_args().name), indent=1))
