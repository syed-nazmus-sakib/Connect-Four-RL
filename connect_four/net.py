"""Policy + value network — a small AlphaZero-style residual CNN.

Input :  (B, 2, 6, 7) planes from ``ConnectFour.encode()``
Output:  policy logits (B, 7)  and  value (B, 1) in [-1, 1]

``NetEvaluator`` adapts the network to the MCTS ``evaluator`` interface,
with a per-instance position cache keyed on ``game.key()``.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .engine import COLS, ROWS, ConnectFour


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class ResBlock(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(x + y)


class AZNet(nn.Module):
    def __init__(self, channels: int = 64, blocks: int = 4) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(2, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.trunk = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])
        self.policy_head = nn.Sequential(
            nn.Conv2d(channels, 2, 1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(2 * ROWS * COLS, COLS),
        )
        self.value_head = nn.Sequential(
            nn.Conv2d(channels, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(inplace=True),
            nn.Flatten(),
            nn.Linear(ROWS * COLS, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.trunk(self.stem(x))
        return self.policy_head(h), self.value_head(h)


class NetEvaluator:
    """MCTS evaluator backed by the network. ``evaluator(game) -> (priors, v)``."""

    def __init__(self, model: AZNet, device: torch.device | None = None, cache_size: int = 200_000) -> None:
        self.device = device or pick_device()
        self.model = model.to(self.device).eval()
        self.cache: dict[bytes, tuple[np.ndarray, float]] = {}
        self.cache_size = cache_size

    def __call__(self, game: ConnectFour) -> tuple[np.ndarray, float]:
        k = game.key()
        hit = self.cache.get(k)
        if hit is not None:
            return hit
        x = torch.from_numpy(game.encode()).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits, value = self.model(x)
        priors = F.softmax(logits[0], dim=0).cpu().numpy()
        out = (priors, float(value.item()))
        if len(self.cache) < self.cache_size:
            self.cache[k] = out
        return out


def save_checkpoint(model: AZNet, path, **meta) -> None:
    torch.save({"state_dict": model.state_dict(), **meta}, path)


def load_checkpoint(path, device: torch.device | None = None) -> tuple[AZNet, dict]:
    ckpt = torch.load(path, map_location=device or "cpu", weights_only=True)
    model = AZNet(
        channels=ckpt.get("channels", 64),
        blocks=ckpt.get("blocks", 4),
    )
    model.load_state_dict(ckpt["state_dict"])
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    return model, meta
