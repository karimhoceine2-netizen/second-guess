"""Train the doubt meter and compare it fairly with cheap tricks.

Fixed before any result was seen:
- Only attempts whose visible test is green count. Checking a red test needs no meter.
- Main question: do hidden states add something on top of all cheap signals together?
  The answer is the AUC of `cheap + states` minus the AUC of `cheap`, on exercises left out.
- Layer, state kind and penalty are chosen inside the training part only (nested folds).
- The final exam is never loaded here.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .attempts import CHEAP, KINDS, LAYERS, Table, load_attempts
from .decide import decide
from .measure import auc, auc_draws, calibration_error, draws, fold_margin, margin
from .probe import Probe, fit_logistic, sigmoid
from .source import ROOT

PARTS = 32
PENALTIES = (1.0, 10.0, 100.0)
CHOICES = [(kind, layer, penalty) for kind in KINDS for layer in range(len(LAYERS)) for penalty in PENALTIES]
CLEAR = 0.05  # Second look, also fixed beforehand: leave out fixes that fail fewer than 5% of the hidden tests.
MIN_WRONG = 20  # With fewer green-but-wrong attempts a number would mean nothing.


def make_folds(group: np.ndarray, correct: np.ndarray, count: int, seed: int) -> np.ndarray:
    """Give whole exercises to a fold, and spread wrong attempts evenly over the folds."""
    names = np.random.default_rng(seed).permutation(np.unique(group))
    wrong = {name: int((~correct[group == name]).sum()) for name in names}
    size = {name: int((group == name).sum()) for name in names}
    load, fold_of = np.zeros((count, 2)), {}
    for name in sorted(names, key=lambda n: -wrong[n]):  # Stable sort: ties stay shuffled.
        best = min(range(count), key=lambda f: (load[f, 0], load[f, 1]) if wrong[name] else (load[f, 1], load[f, 0]))
        fold_of[name] = best
        load[best] += wrong[name], size[name]
    return np.array([fold_of[name] for name in group])


def _state(table: Table, kind: str, layer: int) -> np.ndarray:
    return table.states[kind][:, layer].astype(np.float64)


def choose(table: Table, seed: int) -> tuple[str, int, float]:
    """Try every choice with folds inside this table and return the best one."""
    folds = make_folds(table.group, table.correct, 4, seed)
    totals = Counter()
    for kind in KINDS:
        for layer in range(len(LAYERS)):
            x = _state(table, kind, layer)
            scores = {p: np.zeros(len(x)) for p in PENALTIES}
            for fold in range(4):
                train, test = folds != fold, folds == fold
                base = Probe.fit(x[train], table.correct[train], PENALTIES[0], PARTS)
                z = (x - base.mean) / base.scale @ base.directions
                for p in PENALTIES:  # Scaling and PCA do not depend on the penalty.
                    w, b = fit_logistic(z[train], table.correct[train].astype(float), p)
                    scores[p][test] = z[test] @ w + b
            for p in PENALTIES:
                totals[kind, layer, p] = auc(scores[p], table.correct, folds)
    return max(CHOICES, key=lambda choice: totals[choice])


def _inner_scores(table: Table, choice: tuple[str, int, float], seed: int) -> np.ndarray:
    """State scores for the training rows, each from a probe that never saw that exercise."""
    kind, layer, penalty = choice
    x, folds, out = _state(table, kind, layer), make_folds(table.group, table.correct, 4, seed + 50), np.zeros(len(table.task))
    for fold in range(4):
        out[folds == fold] = Probe.fit(x[folds != fold], table.correct[folds != fold], penalty, PARTS).score(x[folds == fold])
    return out


def fit_meter(train: Table, seed: int = 0) -> tuple[Callable[[Table], dict[str, np.ndarray]], dict]:
    """Learn from `train`. Returns a function that scores new attempts, and the learned parts."""
    choice = choose(train, seed)
    kind, layer, penalty = choice
    state = Probe.fit(_state(train, kind, layer), train.correct, penalty, PARTS)
    cheap = Probe.fit(train.cheap, train.correct, 1.0)
    both = Probe.fit(np.column_stack([train.cheap, _inner_scores(train, choice, seed)]), train.correct, 1.0)
    singles = {name: Probe.fit(train.cheap[:, [i]], train.correct, 1.0) for i, name in enumerate(CHEAP)}

    def score(table: Table) -> dict[str, np.ndarray]:
        inside = state.score(_state(table, kind, layer))
        found = {name: probe.score(table.cheap[:, [i]]) for i, (name, probe) in enumerate(singles.items())}
        return found | {"cheap": cheap.score(table.cheap), "states": inside,
                        "cheap + states": both.score(np.column_stack([table.cheap, inside]))}

    return score, {"kind": kind, "layer": LAYERS[layer], "penalty": penalty, "state": state, "both": both}


def compare(table: Table, repeats: int = 3, folds: int = 5, times: int = 2000) -> dict:
    """Score every attempt with a meter that never saw its exercise, then measure."""
    correct, weights = table.correct, draws(table.group, times)
    names, tasks = np.unique(table.task, return_inverse=True)
    real: dict[str, list] = {}
    chances = {name: np.zeros(len(correct)) for name in ("cheap", "cheap + states")}
    spread: dict[str, list] = {}
    choices, per_fold = Counter(), {"all": [], "same bug": []}
    for repeat in range(repeats):
        fold = make_folds(table.group, correct, folds, 100 + repeat)
        scores: dict[str, np.ndarray] = {}
        for f in range(folds):
            score, parts = fit_meter(table.pick(fold != f), seed=repeat)
            choices[f"{parts['kind']} layer {parts['layer']}"] += 1
            for name, values in score(table.pick(fold == f)).items():
                scores.setdefault(name, np.zeros(len(correct)))[fold == f] = values
        for f in range(folds):
            test = fold == f
            for kind, block in (("all", None), ("same bug", tasks[test])):
                a, b = (auc(scores[name][test], correct[test], block) for name in ("cheap + states", "cheap"))
                per_fold[kind].append(a - b)
        for name in chances:
            chances[name] += sigmoid(scores[name]) / repeats
        # Compare only inside a fold: scores from different meters are not on one scale.
        for name, values in scores.items():
            for block, kind in ((fold, "all"), (tasks, "same bug")):
                real.setdefault(f"{name}|{kind}", []).append(auc(values, correct, block))
                spread.setdefault(f"{name}|{kind}", []).append(auc_draws(values, correct, block, weights))
    result = {"choices": dict(choices.most_common()), "auc": {}, "gain": {}, "policy": decide(table, chances, weights)}
    mean = {key: np.mean(value, axis=0) for key, value in spread.items()}
    for key in real:
        result["auc"][key] = {"value": float(np.mean(real[key])), "margin": margin(mean[key])}
    for kind in ("all", "same bug"):
        a, b = f"cheap + states|{kind}", f"cheap|{kind}"
        ways = {"exercises": margin(mean[a] - mean[b]), "retraining": fold_margin(per_fold[kind], folds)}
        # Two sources of luck, and the widest margin decides. The first one alone said yes too often on pretend data.
        widest = [float(np.nanmin([w[0] for w in ways.values()])), float(np.nanmax([w[1] for w in ways.values()]))]
        result["gain"][kind] = {"value": float(np.mean(real[a]) - np.mean(real[b])), "margin": widest, "ways": ways}
    return result


def calibrate(score: np.ndarray, correct: np.ndarray, group: np.ndarray) -> tuple[float, float, dict]:
    """Learn to turn a score into an honest percentage, and test that on exercises left out."""
    fold, chance = make_folds(group, correct, 4, 7), np.zeros(len(score))
    for f in range(4):
        w, b = fit_logistic(score[fold != f, None], correct[fold != f].astype(float), 0.01)
        chance[fold == f] = sigmoid(score[fold == f] * w[0] + b)
    w, b = fit_logistic(score[:, None], correct.astype(float), 0.01)
    return float(w[0]), b, {"raw": calibration_error(sigmoid(score), correct), "adjusted": calibration_error(chance, correct)}


def train(folder: Path, out: Path) -> dict:
    everything = load_attempts(folder, ("meter_train", "meter_calibration"))
    table = everything.pick(everything.green & (everything.split == "meter_train"))
    held = everything.pick(everything.green & (everything.split == "meter_calibration"))
    report = {"train": dict(Counter(table.label.tolist())), "calibration": dict(Counter(held.label.tolist())),
              "bugs": len(set(table.task)), "exercises": len(set(table.group))}
    names, tasks = np.unique(table.task, return_inverse=True)
    report["bugs_with_both"] = sum(bool(0 < table.correct[tasks == t].sum() < (tasks == t).sum()) for t in range(len(names)))
    enough = min((~table.correct).sum(), table.correct.sum()) >= MIN_WRONG and len(set(table.group[~table.correct])) >= 10
    report["enough_data"] = bool(enough)
    if enough:
        report |= compare(table)
        if table.failing is not None:
            clear = table.pick(table.correct | (table.failing >= CLEAR))
            report["clear_wrong"] = int((~clear.correct).sum())
            if report["clear_wrong"] >= MIN_WRONG:
                found = compare(clear)
                report["clear"] = {"auc": found["auc"], "gain": found["gain"]}
        score, parts = fit_meter(table)
        slope, shift = 1.0, 0.0
        if min((~held.correct).sum(), held.correct.sum()) >= 8:
            slope, shift, report["calibration_error"] = calibrate(score(held)["cheap + states"], held.correct, held.group)
        state, both = parts["state"], parts["both"]
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "meter.npz", kind=parts["kind"], layer=parts["layer"], slope=slope, shift=shift,
                 **{f"{n}_{f}": getattr(p, f) for n, p in (("state", state), ("both", both))
                    for f in ("mean", "scale", "directions", "weights", "bias") if getattr(p, f) is not None})
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    return report


NAMES = {"prompt_length": "length of the prompt", "reply_length": "length of the reply",
         "average_certainty": "average certainty", "lowest_certainty": "lowest certainty",
         "agreement": "same answer when trying again",
         "says_correct": "what the model itself says", "cheap": "all cheap signals",
         "states": "hidden states only", "cheap + states": "DOUBT METER"}


def show(report: dict) -> str:
    lines = [f"Green attempts to learn from: {report['train']}, from {report['bugs']} bugs and {report['exercises']} exercises",
             f"Bugs with both right and wrong green attempts: {report['bugs_with_both']}"]
    if not report["enough_data"]:
        return "\n".join(lines + ["TOO LITTLE DATA: too few green attempts are wrong, so no meter was made."])
    lines += ["", f"{'0.50 = guessing, 1.00 = perfect':<38}{'all bugs':<24}same bug"]
    for name, label in NAMES.items():
        cells = [report["auc"][f"{name}|{kind}"] for kind in ("all", "same bug")]
        lines.append(f"{label:<38}" + "".join(f"{c['value']:.2f} ({c['margin'][0]:.2f} to {c['margin'][1]:.2f})".ljust(24) for c in cells))
    gain = report["gain"]["all"]
    low, high = gain["margin"]
    verdict = "YES, they add something" if low > 0 else "NO, they make it worse" if high < 0 else "NOT PROVEN"
    lines += ["", f"Gain from the hidden states: {gain['value']:+.3f} ({low:+.3f} to {high:+.3f}) -> {verdict}"]
    if "clear" in report:
        extra, (a, b) = report["clear"], report["clear"]["gain"]["all"]["margin"]
        lines.append(f"Clear mistakes only ({report['clear_wrong']}): meter {extra['auc']['cheap + states|all']['value']:.2f}, "
                     f"cheap {extra['auc']['cheap|all']['value']:.2f}, gain {extra['gain']['all']['value']:+.3f} ({a:+.3f} to {b:+.3f})")
    lines += ["", f"{'Human checks':<18}{'always first green':>22}{'most common answer':>25}{'cheap signals':>19}{'DOUBT METER':>15}   (wrong among accepted)"]
    for share, row in report["policy"]["table"].items():
        cells = [f"{row[n]:.0%}" for n in ("first green", "most common", "cheap", "cheap + states")]
        lines.append(f"{float(share):<18.0%}{cells[0]:>22}{cells[1]:>25}{cells[2]:>19}{cells[3]:>15}")
    low, high = report["policy"]["gain_margin"]
    lines.append(f"Fewer mistakes than with cheap signals, 20% to a human: {report['policy']['gain']:+.1%} ({low:+.1%} to {high:+.1%})")
    if "calibration_error" in report:
        c = report["calibration_error"]
        lines.append(f"Percentages are off by {c['adjusted']:.0%} on average (without calibration {c['raw']:.0%})")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", nargs="?", default="base")
    folder = ROOT / "runs" / parser.parse_args().name
    print(show(train(folder, folder.with_name(folder.name + "_meter"))))
