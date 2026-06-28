"""The hero's policy networks: encoded prose features -> action logits.

A small MLP is plenty for Phase 1 — the encoder already binds kind/direction into
features a near-linear head can exploit. ``torch`` is imported here (RL extra only);
nothing in the base sim imports this module.
"""

import torch
from torch import nn


class PolicyNet(nn.Module):
    """The original Phase-1 policy: a compact one-hidden-layer MLP."""

    def __init__(self, input_dim: int, n_actions: int, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DeepPolicyNet(nn.Module):
    """A deeper normalized MLP with GELU nonlinearities."""

    def __init__(self, input_dim: int, n_actions: int, hidden: int = 96) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _ResidualBlock(nn.Module):
    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class ResidualPolicyNet(nn.Module):
    """A skip-connected MLP that can learn deeper corrections without losing the base signal."""

    def __init__(self, input_dim: int, n_actions: int, hidden: int = 96) -> None:
        super().__init__()
        self.input = nn.Linear(input_dim, hidden)
        self.blocks = nn.Sequential(_ResidualBlock(hidden), _ResidualBlock(hidden))
        self.output = nn.Sequential(nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, n_actions))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.blocks(self.input(x)))


POLICY_NETS: dict[str, type[nn.Module]] = {
    "mlp": PolicyNet,
    "deep": DeepPolicyNet,
    "residual": ResidualPolicyNet,
}


def policy_net_choices() -> tuple[str, ...]:
    return tuple(POLICY_NETS)


def build_policy_net(name: str, input_dim: int, n_actions: int) -> nn.Module:
    try:
        cls = POLICY_NETS[name]
    except KeyError as exc:
        choices = ", ".join(policy_net_choices())
        raise ValueError(f"unknown policy net '{name}' (choose one of: {choices})") from exc
    return cls(input_dim, n_actions)
