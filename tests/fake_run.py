"""Make a pretend collection run with a known answer, in the same files as the real one."""

import json
from pathlib import Path

import numpy as np

LAYERS, WIDTH = 25, 48


def make(folder: Path, world: str, exercises: int = 60, seed: int = 0) -> None:
    """Worlds: signal (states know), weak (states know a little), trap (nothing to learn), cheap (only certainty knows), difficulty (only the bug matters)."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    truth = rng.normal(size=WIDTH)
    truth /= np.linalg.norm(truth)
    for e in range(exercises):
        own = rng.normal(size=(LAYERS, WIDTH)) * 2  # What makes this exercise recognisable.
        lucky = rng.random() < 0.55
        for bug in range(2):
            level, arrays, attempts = rng.normal(), {}, []
            before = own + rng.normal(size=(LAYERS, WIDTH)) * 0.3
            if world == "difficulty":
                before = before + 3 * level * truth
            arrays["before"] = before.astype(np.float16)
            for n in range(4):
                hint, sure = rng.normal(), rng.normal()
                pull = {"signal": 2 * hint, "weak": hint, "trap": 0, "cheap": 2 * sure, "difficulty": 2 * level}[world]
                good = lucky if world == "trap" else rng.random() < 1 / (1 + np.exp(-pull))
                state = before + rng.normal(size=(LAYERS, WIDTH)) * 0.3
                if world in ("signal", "weak"):
                    state = state + 3 * hint * truth
                arrays[f"last_{n}"] = arrays[f"mean_{n}"] = state.astype(np.float16)
                arrays[f"logprobs_{n}"] = (-np.exp(rng.normal(size=20) * 0.1 - 1 - 0.5 * sure)).astype(np.float32)
                label = "visible_failed" if rng.random() < 0.15 else "correct" if good else "green_but_wrong"
                reply = f"```python\ndef f(x):\n    return x + {rng.integers(3)}\n```"
                attempts.append({"label": label, "reason": "ok", "finished": True, "tokens": 20, "reply": reply,
                                 "says_correct": None if label == "visible_failed" else float(rng.normal())})
            name = f"Fake_{e}__bug{bug}"
            record = {"id": name, "family": f"Fake_{e}", "split": "meter_calibration" if e % 4 == 0 else "meter_train",
                      "rule": "fake", "failing_share": 1.0, "prompt_chars": int(rng.integers(300, 900)), "attempts": attempts}
            np.savez(folder / f"{name}.npz", **arrays)
            (folder / f"{name}.json").write_text(json.dumps(record))
