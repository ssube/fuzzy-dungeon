"""CV heads: an image channel -> the same ``[dim]`` feature vector the text head produces.

Per spec Component #2 the observation head must match the channel's modality. Image channels
(``colormap``/``indexed``/``purpose``/``depth``/``heatmap``) feed this small trainable CNN — one
head per modality — whose output is L2-normalized to the same scale as
:func:`~dungeon.rl.encode.encode_prose`, so text and image features stack into one
``[n_channels, dim]`` matrix the trust softmax weights uniformly.
"""

import torch
from torch import nn


class ImageHead(nn.Module):
    """``[C, H, W]`` image -> L2-normalized ``[dim]`` feature (Conv→ReLU→GAP→Linear→norm)."""

    def __init__(self, in_channels: int, dim: int, hidden: int = 8) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.lin = nn.Linear(hidden, dim)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = image.unsqueeze(0)  # [1, C, H, W]
        x = torch.relu(self.conv(x))
        x = self.pool(x).flatten(1)  # [1, hidden]
        x = self.lin(x).squeeze(0)  # [dim]
        return torch.nn.functional.normalize(x, dim=0)
