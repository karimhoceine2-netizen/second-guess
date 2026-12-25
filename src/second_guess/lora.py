"""LoRA from scratch: teach a frozen model something new with small extra matrices.

The big weights never change. Next to each chosen layer sits a detour of two thin matrices, A and B.
Output = old output + B(A(x)) * scale. B starts at zero, so a fresh model behaves exactly as before.
"""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

SKIP = ("lm_head", "in_proj_a", "in_proj_b")  # The output layer and two tiny gates stay untouched.


class LoraLinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, scale: float) -> None:
        super().__init__()
        self.base, self.scale = base, scale
        place = {"device": base.weight.device, "dtype": torch.float32}  # float32 keeps tiny updates.
        self.a = nn.Parameter(torch.randn(rank, base.in_features, **place) / rank**0.5 * 0.02)
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, **place))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        detour = (x.to(self.a.dtype) @ self.a.T) @ self.b.T * self.scale
        return self.base(x) + detour.to(x.dtype)


def add_lora(model: nn.Module, rank: int = 16, scale: float = 2.0) -> list[nn.Parameter]:
    """Freeze the model, add detours and return the only numbers that may still learn."""
    for weight in model.parameters():
        weight.requires_grad_(False)
    chosen = [(name, m) for name, m in model.named_modules() if isinstance(m, nn.Linear) and not name.endswith(SKIP)]
    for name, layer in chosen:
        parent, _, last = name.rpartition(".")
        setattr(model.get_submodule(parent), last, LoraLinear(layer, rank, scale))
    return [weight for weight in model.parameters() if weight.requires_grad]


def save_lora(model: nn.Module, path: Path, **about: str) -> None:
    parts = {f"{name}.{side}": getattr(m, side).detach().cpu().contiguous()
             for name, m in model.named_modules() if isinstance(m, LoraLinear) for side in ("a", "b")}
    path.parent.mkdir(parents=True, exist_ok=True)
    scale = next(m.scale for m in model.modules() if isinstance(m, LoraLinear))
    temporary = path.with_suffix(".tmp")
    save_file(parts, temporary, metadata={"scale": str(scale), **about})
    temporary.replace(path)


def load_lora(model: nn.Module, path: Path) -> None:
    """Add detours to a clean model and fill them. Refuses a file that does not fit exactly."""
    from safetensors import safe_open

    with safe_open(path, "pt") as file:
        scale = float(file.metadata()["scale"])
    parts = load_file(path)
    rank = next(value.shape[0] for name, value in parts.items() if name.endswith(".a"))
    add_lora(model, rank, scale)
    places = {f"{name}.{side}": getattr(m, side) for name, m in model.named_modules() if isinstance(m, LoraLinear) for side in ("a", "b")}
    if places.keys() != parts.keys():
        raise ValueError(f"{path} was made for another model")
    with torch.no_grad():
        for name, value in parts.items():
            places[name].copy_(value)
    for weight in model.parameters():
        weight.requires_grad_(False)
