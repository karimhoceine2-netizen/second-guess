"""Runs inside the sandbox. It gets code and inputs, and never sees expected answers."""

import json
import os
import sys
from ast import literal_eval


def main() -> None:
    job = json.loads(sys.stdin.buffer.read())
    # Keep a private copy of the result channel, then silence whatever the code prints.
    out = os.fdopen(os.dup(1), "w")
    null = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1)
    os.dup2(null, 2)

    def report(row: dict) -> None:
        out.write(json.dumps(row) + "\n")
        out.flush()

    space: dict = {"__name__": "candidate"}
    try:
        exec(compile(job["code"], "candidate.py", "exec"), space)
        function = space[job["entry"]]
    except BaseException as error:
        report({"load_error": type(error).__name__})
        return
    report({"loaded": True})

    for index, text in enumerate(job["inputs"]):
        try:
            value = function(*literal_eval(text))
            report({"case": index, "value": repr(value)})
        except BaseException as error:
            report({"case": index, "error": type(error).__name__})


main()
