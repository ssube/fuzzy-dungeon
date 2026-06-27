"""The CV head maps an image channel to the same unit-norm [dim] vector as the text head."""

import torch

from dungeon.rl.heads import ImageHead


def test_image_head_outputs_unit_norm_dim_vector() -> None:
    head = ImageHead(in_channels=3, dim=16)
    out = head(torch.randn(3, 5, 7))
    assert out.shape == (16,)
    assert torch.isclose(out.norm(), torch.tensor(1.0), atol=1e-5)


def test_image_head_is_spatial_size_agnostic() -> None:
    head = ImageHead(in_channels=1, dim=8)
    # AdaptiveAvgPool means different crop sizes still produce a [dim] vector.
    assert head(torch.randn(1, 5, 5)).shape == (8,)
    assert head(torch.randn(1, 9, 9)).shape == (8,)
