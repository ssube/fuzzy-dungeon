"""The hero's policy network: encoded prose features -> action logits.

A small MLP is plenty for Phase 1 — the encoder already binds kind/direction into
features a near-linear head can exploit. ``torch`` is imported here (RL extra only);
nothing in the base sim imports this module.
"""

import torch
from torch import nn


class PolicyNet(nn.Module):
    def __init__(self, input_dim: int, n_actions: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
