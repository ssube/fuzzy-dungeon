"""The observation as a stack of trusted channels, and how it becomes policy features.

A cohort's lenses (text + image) define its channel stack. The canonical order is **text
channels first, then image channels**, in lens order — so the trust-logit indices, the recorded
``Trusts`` edges, and the feature rows all line up. :class:`Observation` is the per-tick value of
that stack; :func:`build_features` encodes it the way the policy consumes it: text via the hashed
:func:`~dungeon.rl.encode.encode_prose`, images handed raw (as ``[C, H, W]`` tensors) to the
policy's per-modality CV heads. Integer image layers are cast to float for PyTorch convolutions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import torch

from dungeon.conveyor.lens import Lens
from dungeon.rl.encode import encode_prose


@dataclass
class Observation:
    """One tick of the channel stack: text channels by name, image channels by name."""

    text: dict[str, str] = field(default_factory=dict)
    images: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass(frozen=True)
class StackSpec:
    """The fixed channel layout of a cohort's lenses (drives policy + feature shapes)."""

    text_names: list[str]
    image_specs: dict[str, int]  # name -> in_channels

    @property
    def channel_names(self) -> list[str]:
        """All channels in canonical order (text first, then image)."""
        return [*self.text_names, *self.image_specs]


def stack_spec(lenses: Sequence[Lens]) -> StackSpec:
    """Derive the canonical channel layout from a cohort's lenses."""
    text_names = [lens.name for lens in lenses if lens.kind == "text"]
    image_specs = {
        lens.name: int(lens.out_channels) for lens in lenses if lens.kind == "image"
    }
    return StackSpec(text_names=text_names, image_specs=image_specs)


def build_features(
    obs: Observation, spec: StackSpec, dim: int
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Encode an observation into ``[n_text, dim]`` text feats + ``{name: [C, H, W]}`` images."""
    if spec.text_names:
        stacked = np.stack([encode_prose(obs.text[name], dim) for name in spec.text_names])
        text_feats = torch.from_numpy(stacked)
    else:
        text_feats = torch.empty(0, dim)
    image_layers = {
        name: torch.from_numpy(np.ascontiguousarray(obs.images[name].transpose(2, 0, 1))).float()
        for name in spec.image_specs
    }
    return text_feats, image_layers
