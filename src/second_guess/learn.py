"""Train a new version of the agent on its own fixes that passed every hidden test."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import torch

from .attempts import _shape
from .collect import wait_for_charger
from .dataset import load_rows
from .gate import NIGHTS
from .lora import add_lora, save_lora
from .practice import practice_file
from .prompt import build_prompt
from .source import ROOT
from .verdict import extract_code

LOW, HIGH, PER_BUG = 0.25, 0.625, 2  # Learn from bugs that sometimes work: 2 to 5 out of 8.


@dataclass(frozen=True)
class Lesson:
    bug: str
    family: str
    prompt: str
    reply: str


def find_lessons(folders: list[Path]) -> list[Lesson]:
    """Different correct fixes for bugs the agent solves sometimes. Only from the agent_train group."""
    extra = [practice_file(night) for night in range(1, NIGHTS + 1)]
    found = load_rows() + [row for path in extra if path.exists() for row in load_rows(path=path)]
    rows = {row.task.id: row for row in found if row.split == "agent_train"}
    lessons = []
    for folder in folders:
        for path in sorted(folder.glob("*.json")):
            record = json.loads(path.read_text())
            if record["split"] != "agent_train":
                continue
            row, attempts = rows[record["id"]], record["attempts"]
            good = [a for a in attempts if a["label"] == "correct"]
            if not LOW <= len(good) / len(attempts) <= HIGH:
                continue
            different = {_shape(a["reply"]): a for a in reversed(good)}
            for attempt in list(different.values())[:PER_BUG]:
                # Only the code block: extra chatter is not worth learning.
                reply = f"```python\n{extract_code(attempt['reply']).strip()}\n```"
                lessons.append(Lesson(record["id"], record["family"], build_prompt(row.task), reply))
    return list(dict.fromkeys(lessons))


def reply_loss(model: torch.nn.Module, question: list[int], reply: list[int], device: str) -> torch.Tensor:
    """How surprised the model is by the reply. The question itself is never graded."""
    ids = torch.tensor([question + reply], device=device)
    # Scores for the question are never used. Leaving them out saves about a gigabyte on long bugs.
    logits = model(input_ids=ids, use_cache=False, logits_to_keep=len(reply) + 1).logits[0, :-1].float()
    return torch.nn.functional.cross_entropy(logits, ids[0, len(question) :])


def fit(model: torch.nn.Module, lessons: list[tuple[list[int], list[int]]], check: list[tuple[list[int], list[int]]],
        device: str, epochs: int = 3, rate: float = 1e-4, together: int = 8, seed: int = 0, say=print, wait=lambda: None) -> list[float]:
    """Train the detours. Keeps the epoch that did best on exercises held back from training."""
    torch.manual_seed(seed)
    learnable = add_lora(model)
    # Recompute each layer on the way back instead of remembering it: slower, but far less memory.
    model.gradient_checkpointing_enable({"use_reentrant": False})
    optimizer = torch.optim.AdamW(learnable, lr=rate, weight_decay=0.01)

    def surprise() -> float:
        model.eval()
        with torch.no_grad():
            return sum(float(reply_loss(model, q, r, device)) for q, r in check) / len(check)

    history = [surprise()]
    best, kept = history[0], [w.detach().clone() for w in learnable]
    order, steps = random.Random(seed), 0
    for epoch in range(epochs):
        model.train()
        shuffled = order.sample(lessons, len(lessons))
        for start in range(0, len(shuffled), together):
            wait()
            batch = shuffled[start : start + together]
            for question, reply in batch:
                (reply_loss(model, question, reply, device) / len(batch)).backward()
            size = torch.nn.utils.clip_grad_norm_(learnable, 1.0)
            if not torch.isfinite(size):
                raise RuntimeError("training blew up: the update is not a finite number")
            steps += 1
            for group in optimizer.param_groups:
                group["lr"] = rate * min(1.0, steps / 5)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if device == "mps":
                torch.mps.empty_cache()
        history.append(surprise())
        say(f"epoch {epoch + 1}: surprise on held-back exercises {history[-1]:.4f} (start {history[0]:.4f})")
        if history[-1] < best:
            best, kept = history[-1], [w.detach().clone() for w in learnable]
    with torch.no_grad():
        for weight, value in zip(learnable, kept):
            weight.copy_(value)
    model.eval()
    return history


def main() -> None:
    from .agent import Agent

    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="folders under runs/ to learn from")
    parser.add_argument("--out", required=True, help="name of the new version")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0, help="another number repeats the training with other luck")
    parser.add_argument("--only-on-charger", action="store_true", help="pause while the laptop runs on battery")
    parser.add_argument("--dry", action="store_true", help="only count the lessons")
    options = parser.parse_args()
    lessons = find_lessons([ROOT / "runs" / name for name in options.runs])
    families = sorted({lesson.family for lesson in lessons})
    print(f"{len(lessons)} lessons from {len({l.bug for l in lessons})} bugs and {len(families)} exercises", flush=True)
    if options.dry:
        return
    if len(families) < 20:
        raise SystemExit("too few exercises to learn from")
    held = set(random.Random(0).sample(families, max(4, len(families) // 8)))
    agent = Agent()

    def tokens(lesson: Lesson) -> tuple[list[int], list[int]]:
        question = agent._encode(lesson.prompt)["input_ids"][0].tolist()
        return question, agent.tokenizer.encode(lesson.reply, add_special_tokens=False) + [agent.tokenizer.eos_token_id]

    train = [tokens(l) for l in lessons if l.family not in held]
    check = [tokens(l) for l in lessons if l.family in held]
    history = fit(agent.model, train, check, agent.device, options.epochs, seed=options.seed,
                  say=lambda text: print(text, flush=True), wait=wait_for_charger if options.only_on_charger else lambda: None)
    save_lora(agent.model, ROOT / "models" / "versions" / f"{options.out}.safetensors",
              lessons=str(len(lessons)), runs=",".join(options.runs), history=json.dumps(history))


if __name__ == "__main__":
    main()
