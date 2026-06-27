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

from dungeon.rl.heads import ImageHead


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


class MultiModalTrustPolicy(nn.Module):
    """Phase 3: one flat trust softmax over **all** channels — text *and* image lenses.

    Channels are ordered canonically: the ``n_text`` text channels (prose/text/json, each
    pre-encoded to ``[dim]`` by the hashed text head) first, then the image channels in
    ``image_specs`` order (each rendered ``[C, H, W]`` array run through its own
    :class:`ImageHead` to a ``[dim]`` feature). The convex trust weights combine the stacked
    ``[n_channels, dim]`` features exactly as :class:`TrustPolicyNet` does — generalizing
    "which conveyor to believe" to "which lens to believe," so ``F_j`` aggregates over every
    fallible lens, none privileged.
    """

    def __init__(
        self,
        dim: int,
        n_text: int,
        image_specs: dict[str, int],
        n_actions: int,
        hidden: int = 64,
    ) -> None:
        super().__init__()
        self.n_text = n_text
        self.image_names = list(image_specs)
        self.n_channels = n_text + len(self.image_names)
        self.trust_logits = nn.Parameter(torch.zeros(self.n_channels))
        self.image_heads = nn.ModuleDict(
            {name: ImageHead(image_specs[name], dim) for name in self.image_names}
        )
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, n_actions),
        )

    def _features(
        self, text_feats: torch.Tensor, image_layers: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        if self.n_text:
            parts.append(text_feats)  # [n_text, dim]
        if self.image_names:
            img_feats = [self.image_heads[name](image_layers[name]) for name in self.image_names]
            parts.append(torch.stack(img_feats))
        return torch.cat(parts, dim=0)  # [n_channels, dim]

    def forward(
        self, text_feats: torch.Tensor, image_layers: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """``(text_feats[n_text,dim], image_layers{name->[C,H,W]})`` -> action logits."""
        feats = self._features(text_feats, image_layers)
        weights = torch.softmax(self.trust_logits, dim=0)  # [n_channels]
        combined = weights @ feats  # [dim]
        return self.net(combined)

    @property
    def trust_weights(self) -> torch.Tensor:
        """The current trust distribution (detached) over all channels, for the ``Trusts`` edges."""
        return torch.softmax(self.trust_logits, dim=0).detach()
