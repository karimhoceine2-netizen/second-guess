"""Show random bugs next to the working code, so a person can read them."""

import difflib
import json
import random
import sys

from .build_dataset import TASKS
from .source import load_exercises


def main() -> None:
    if not TASKS.exists():
        raise SystemExit("There is no dataset yet. Run first: ./lab rebuild")
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    good = {exercise.family: exercise.code for exercise in load_exercises()}
    # The final test stays closed, also for our own eyes.
    rows = [row for row in map(json.loads, TASKS.open()) if row["split"] != "final"]
    for row in random.sample(rows, min(count, len(rows))):
        print("=" * 70)
        print(f"{row['id']}   fails {row['failing_share']:.0%} of the tests")
        print(row["description"][:300], "\n")
        changed = difflib.unified_diff(good[row["family"]].splitlines(), row["buggy_code"].splitlines(), lineterm="", n=2)
        print("\n".join(list(changed)[2:]))
        print(f"\nVisible test: {row['entry']}{row['visible'][0]['args'][:150]} -> {row['visible'][0]['expected'][:100]}")


if __name__ == "__main__":
    main()
