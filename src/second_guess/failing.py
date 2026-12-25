"""How wrong is a wrong fix? Judge every green-but-wrong attempt again and store the share of failing tests."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from .dataset import load_rows
from .sandbox import run_cases
from .source import ROOT
from .verdict import extract_code


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", nargs="?", default="base")
    folder = ROOT / "runs" / parser.parse_args().name
    tasks = {row.task.id: row.task for row in load_rows()}
    jobs = [(record["id"], number, extract_code(attempt["reply"]))
            for record in (json.loads(path.read_text()) for path in sorted(folder.glob("*.json")))
            for number, attempt in enumerate(record["attempts"]) if attempt["label"] == "green_but_wrong"]

    def again(job: tuple[str, int, str]) -> tuple[str, float]:
        name, number, code = job
        passed = run_cases(code, tasks[name].entry, tasks[name].hidden).passed
        return f"{name}#{number}", 1 - sum(passed) / len(tasks[name].hidden)

    with ThreadPoolExecutor(4) as pool:
        shares = dict(pool.map(again, jobs))
    changed = [name for name, share in shares.items() if share == 0]
    if changed:
        raise SystemExit(f"these wrong fixes pass when judged again, so the labels are not stable: {changed}")
    folder.with_name(folder.name + "_failing.json").write_text(json.dumps(shares, indent=0))
    small = sum(share < 0.05 for share in shares.values())
    print(f"{len(shares)} green-but-wrong attempts judged again, every label holds. {small} of them fail fewer than 5% of the tests.")


if __name__ == "__main__":
    main()
