"""The hero's trust-weighted policy: learn *which conveyor to believe* while acting.

Phase 2 offers each hero ``n>1`` conveyors at once (the spec's competing representations).
The hero holds a learnable ``trust_logits`` vector; its softmax is a convex weight over the
conveyors (sums to 1) — the ``Trusts`` edge weight, learned as part of the policy. The
encoded proses are combined by a **weighted sum** under those weights, then a small MLP
picks an action.

Why a convex sum and not concatenation: with a fixed weight budget, spending trust on an
uninformative (e.g. constant) channel dilutes the state-discriminative signal the policy
needs to separate actions, so the gradient pushes trust toward channels that actually help.
That allocation pressure is what makes the learned trust *mean* "this source helped me",
which is exactly what the conveyor fitness ``F_j = Σ_i w_ij·R_i`` aggregates.
"""

import torch
from torch import nn


class TrustPolicyNet(nn.Module):
    def __init__(self, dim: int, n_conveyors: int, n_actions: int, hidden: int = 64) -> None:
        super().__init__()
        self.n_conveyors = n_conveyors
        self.trust_logits = nn.Parameter(torch.zeros(n_conveyors))
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """``features`` is ``[n_conveyors, dim]`` -> action logits ``[n_actions]``."""
        weights = torch.softmax(self.trust_logits, dim=0)  # [n_conveyors]
        combined = weights @ features  # convex combination of the channels -> [dim]
        return self.net(combined)

    @property
    def trust_weights(self) -> torch.Tensor:
        """The current trust distribution (detached), to write onto the ``Trusts`` edges."""
        return torch.softmax(self.trust_logits, dim=0).detach()
