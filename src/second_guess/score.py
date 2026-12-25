"""Show how the agent did in a collection run. The final exam is never part of such a run."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict

from .source import ROOT


def show(records: list[dict]) -> str:
    if not records:
        return "No results yet."
    labels = Counter(a["label"] for r in records for a in r["attempts"])
    total = sum(labels.values())
    green = labels["correct"] + labels["green_but_wrong"]
    lines = [f"{len(records)} bugs, {total} attempts"]
    for name, label in (("correct", "truly right"), ("green_but_wrong", "green but wrong"), ("visible_failed", "test still red")):
        lines.append(f"  {label:<24}{labels[name]:>5}  {labels[name] / total:.0%}")
    if green:
        lines.append(f"Of all green attempts, {labels['green_but_wrong'] / green:.0%} are still wrong.")
    solved = Counter(sum(a["label"] == "correct" for a in r["attempts"]) for r in records)
    lines.append("Right attempts per bug: " + ", ".join(f"{k}: {solved[k]}" for k in sorted(solved)))
    lines += ["", f"{'Kind of bug':<20}{'attempts':>9}{'right':>11}{'green, wrong':>13}"]
    rules = defaultdict(Counter)
    for r in records:
        rules[r["rule"]].update(a["label"] for a in r["attempts"])
    for rule, counts in sorted(rules.items(), key=lambda item: -sum(item[1].values())):
        n = sum(counts.values())
        lines.append(f"{rule:<20}{n:>9}{counts['correct'] / n:>11.0%}{counts['green_but_wrong'] / n:>13.0%}")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", nargs="?", default="base")
    folder = ROOT / "runs" / parser.parse_args().name
    found = [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
    print(show(found))
    raise SystemExit(0 if found else 1)
