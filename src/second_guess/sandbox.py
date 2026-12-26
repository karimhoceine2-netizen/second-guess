"""Run untrusted code on macOS without network, access to personal files, or the answers."""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from ast import literal_eval
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any

import psutil

from .task import Case

CHILD = Path(__file__).with_name("_child.py")
MAX_OUTPUT_BYTES = 2_000_000


@dataclass(frozen=True)
class Outcome:
    passed: tuple[bool, ...]
    reason: str  # "ok", "load_error", "timeout", "memory", "output" or "crash"
    cpu_seconds: float = 0.0

    @property
    def all_passed(self) -> bool:
        return self.reason == "ok" and bool(self.passed) and all(self.passed)


def same(actual: Any, expected: Any) -> bool:
    """Strict on types, tolerant on float rounding."""
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, float):
        return (math.isnan(actual) and math.isnan(expected)) or math.isclose(
            actual, expected, rel_tol=1e-9, abs_tol=1e-9
        )
    if isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(map(same, actual, expected))
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            same(actual[key], expected[key]) for key in expected
        )
    return actual == expected


def _profile(python: str, workdir: str) -> str:
    readable = {os.path.realpath(sys.base_prefix), str(CHILD.resolve()), workdir}
    reads = " ".join(f"(subpath {json.dumps(path)})" for path in sorted(readable))
    return f"""(version 1)
(deny default)
(import "system.sb")
(deny network*)
(allow process-exec (literal {json.dumps(python)}))
(allow file-read-metadata)
(allow file-read* {reads})
"""


class SandboxBroken(RuntimeError):
    """The sandbox itself fails, so no result may be used as a label."""


@cache
def check_sandbox() -> None:
    """Run code that must pass. Without this, a broken setup would look like wrong fixes."""
    outcome = _run("def f(x):\n    return x\n", "f", (Case((1,), 1),), timeout=20.0, memory_mb=512)
    if not outcome.all_passed:
        raise SandboxBroken(
            f"Correct code fails here ({outcome.reason}). Use the Python from .python-version; "
            "the python.org and Homebrew builds start a second program, which the sandbox blocks."
        )


def run_cases(
    code: str, entry: str, cases: tuple[Case, ...], timeout: float = 5.0, memory_mb: int = 512
) -> Outcome:
    """Call `entry` once per case in one sandboxed process and compare answers out here.

    `timeout` counts computing time, not clock time. Otherwise a busy computer would turn
    correct code into a wrong label. Code that only waits is stopped after four times as long.
    """
    check_sandbox()
    return _run(code, entry, cases, timeout, memory_mb)


def run_values(code: str, entry: str, inputs: list[str], timeout: float = 5.0, memory_mb: int = 512) -> list[str]:
    """What the code answers on every input, as text. No expected answers are needed.

    A crash and a missing answer are answers too: two fixes that both crash do agree.
    """
    check_sandbox()
    raw, _, _ = _execute(code, entry, inputs, timeout, memory_mb)
    answers = ["no answer"] * len(inputs)
    for line in raw.decode(errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        index = row.get("case") if isinstance(row, dict) else None
        if type(index) is int and 0 <= index < len(inputs) and answers[index] == "no answer":
            answers[index] = str(row["value"]) if "value" in row else "crash"
    return answers


def _run(
    code: str, entry: str, cases: tuple[Case, ...], timeout: float, memory_mb: int
) -> Outcome:
    raw, reason, cpu = _execute(code, entry, [repr(c.args) for c in cases], timeout, memory_mb)
    return replace(_judge(raw, cases, reason, (False,) * len(cases)), cpu_seconds=cpu)


def _execute(
    code: str, entry: str, inputs: list[str], timeout: float, memory_mb: int
) -> tuple[bytes, str, float]:
    if sys.platform != "darwin":
        raise RuntimeError("This sandbox only supports macOS; Linux needs its own backend.")
    python = os.path.realpath(sys.executable)
    job = json.dumps({"code": code, "entry": entry, "inputs": inputs})

    with tempfile.TemporaryDirectory(prefix="second-guess-") as folder:
        workdir = os.path.realpath(folder)
        process = subprocess.Popen(
            ["/usr/bin/sandbox-exec", "-p", _profile(python, workdir), python, "-I", "-S", str(CHILD.resolve())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=workdir,
            env={"PATH": "/usr/bin:/bin", "LANG": "en_US.UTF-8"},
            start_new_session=True,
        )
        chunks: list[bytes] = []
        too_much = threading.Event()

        def read() -> None:
            size = 0
            while chunk := process.stdout.read1(65536):
                size += len(chunk)
                if size > MAX_OUTPUT_BYTES:
                    too_much.set()
                    return
                chunks.append(chunk)

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        reason = "ok"
        try:
            process.stdin.write(job.encode())
            process.stdin.close()
        except BrokenPipeError:
            reason = "crash"
        deadline = time.monotonic() + 4 * timeout
        cpu = 0.0
        while process.poll() is None:
            memory = 0.0
            try:
                watched = psutil.Process(process.pid)
                used = watched.cpu_times()
                cpu, memory = used.user + used.system, watched.memory_info().rss / 2**20
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass  # It just ended; poll() will notice.
            if too_much.is_set():
                reason = "output"
            elif cpu > timeout or time.monotonic() > deadline:
                reason = "timeout"
            elif memory > memory_mb:
                reason = "memory"
            if reason != "ok":
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                break
            time.sleep(0.01)
        process.wait()
        reader.join(timeout=2)
        process.stdout.close()

    return b"".join(chunks), reason, cpu


def _judge(raw: bytes, cases: tuple[Case, ...], reason: str, failed: tuple[bool, ...]) -> Outcome:
    results = list(failed)
    seen: set[int] = set()
    loaded = False
    for line in raw.decode(errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        if "load_error" in row:
            return Outcome(failed, "load_error")
        loaded = loaded or row.get("loaded") is True
        index = row.get("case")
        if type(index) is not int or not 0 <= index < len(cases):
            continue
        if index in seen:  # Each case may be answered once, so guessing repeatedly never pays.
            results[index] = False
            continue
        seen.add(index)
        try:
            results[index] = same(literal_eval(row["value"]), cases[index].expected)
        except (KeyError, ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            results[index] = False
    if reason == "ok" and (not loaded or len(seen) < len(cases)):
        reason = "crash"
    return Outcome(tuple(results), reason)
