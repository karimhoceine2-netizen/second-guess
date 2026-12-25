"""The coding agent: a small open model that proposes fixes, plus its internal state."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .lora import load_lora

MODEL = Path(__file__).parents[2] / "models" / "Qwen3.5-2B"

QUESTION = "Is your corrected code right for every valid input, not only for the test above? Answer with only Yes or No."


@dataclass(frozen=True)
class Attempt:
    reply: str
    tokens: tuple[int, ...]
    finished: bool  # False when the token limit cut the reply off.


class Agent:
    def __init__(self, path: Path = MODEL, device: str | None = None, version: Path | None = None) -> None:
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=torch.float16 if self.device == "mps" else torch.bfloat16, local_files_only=True
        ).to(self.device)
        if version is not None:
            load_lora(self.model, version)
        self.model.eval()

    def _encode(self, prompt: str, *later: str) -> dict[str, torch.Tensor]:
        """Turn a conversation into tokens. Turns alternate: user, assistant, user."""
        roles = ("user", "assistant", "user")
        text = self.tokenizer.apply_chat_template(
            [{"role": role, "content": content} for role, content in zip(roles, (prompt, *later))],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return self.tokenizer(text, return_tensors="pt").to(self.device)

    @torch.inference_mode()
    def propose(self, prompt: str, attempts: int = 4, limit: int = 512, seed: int = 0) -> list[Attempt]:
        """Sample several independent fixes for one prompt."""
        torch.manual_seed(seed)
        inputs = self._encode(prompt)
        start = inputs["input_ids"].shape[1]
        output = self.model.generate(
            **inputs, do_sample=True, temperature=0.8, top_p=0.95, max_new_tokens=limit,
            num_return_sequences=attempts, pad_token_id=self.tokenizer.pad_token_id,
        )
        stops = self.model.generation_config.eos_token_id
        stops = set(stops if isinstance(stops, list) else [stops]) | {self.tokenizer.eos_token_id}
        found = []
        for row in output[:, start:].tolist():
            end = next((i for i, token in enumerate(row) if token in stops), None)
            kept = row if end is None else row[:end]
            text = self.tokenizer.decode(kept, skip_special_tokens=True)
            found.append(Attempt(text, tuple(kept), end is not None))
        return found

    @torch.inference_mode()
    def says_correct(self, prompt: str, reply: str) -> float:
        """Ask the model itself whether its fix is right. Above zero means it leans to yes (log-odds)."""
        logits = self.model(**self._encode(prompt, reply, QUESTION), use_cache=False).logits[0, -1].float()
        yes, no = (
            torch.logsumexp(logits[[self.tokenizer.encode(w, add_special_tokens=False)[0] for w in words]], 0)
            for words in (("Yes", "yes"), ("No", "no"))
        )
        return float(yes - no)

    @torch.inference_mode()
    def state_before_writing(self, prompt: str) -> torch.Tensor:
        """Every layer's internal state at the last prompt token: layers x width."""
        output = self.model(**self._encode(prompt), output_hidden_states=True, use_cache=False)
        return torch.stack([layer[0, -1].float().cpu() for layer in output.hidden_states])

    @torch.inference_mode()
    def read_attempt(self, prompt: str, attempt: Attempt) -> dict[str, torch.Tensor]:
        """Read the prompt plus one finished reply again and record what happened inside.

        `before` is the state just before writing, equal for every attempt at one task.
        `last` and `mean` are the states after writing, which can tell attempts apart.
        `logprobs` holds how likely the model found each token it wrote.
        """
        ids = self._encode(prompt)["input_ids"]
        start = ids.shape[1]
        written = torch.tensor([attempt.tokens], device=self.device, dtype=ids.dtype)
        full = torch.cat([ids, written], dim=1)
        output = self.model(input_ids=full, output_hidden_states=True, use_cache=False)
        layers = torch.stack([layer[0] for layer in output.hidden_states]).float()
        scores = output.logits[0, start - 1 : -1].float().log_softmax(-1)
        return {
            "before": layers[:, start - 1].cpu(),
            "last": layers[:, -1].cpu(),
            "mean": layers[:, start:].mean(1).cpu(),
            "logprobs": scores.gather(1, written[0, :, None])[:, 0].cpu(),
        }
