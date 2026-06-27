"""The vision lens knob: shaders warp fidelity (blur/mask/bit-depth) but never the shape."""

import numpy as np

from dungeon.components import LensGene
from dungeon.render.shaders import (
    BitDepth,
    GaussianBlur,
    Identity,
    Mask,
    ShaderChain,
    chain_from_gene,
)


def _img() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.random((9, 9, 2), dtype=np.float32)


def test_identity_is_a_noop() -> None:
    arr = _img()
    assert np.array_equal(Identity().apply(arr), arr)


def test_blur_changes_values_but_preserves_shape() -> None:
    arr = _img()
    out = GaussianBlur(1.5).apply(arr)
    assert out.shape == arr.shape
    assert not np.allclose(out, arr)


def test_mask_occludes_the_border() -> None:
    arr = np.ones((9, 9, 1), dtype=np.float32)
    out = Mask(0.5).apply(arr)
    assert out[0, 0, 0] == 0.0  # border occluded
    assert out[4, 4, 0] == 1.0  # centre preserved


def test_bit_depth_quantizes() -> None:
    arr = np.array([[[0.1], [0.4], [0.6], [0.9]]], dtype=np.float32)
    out = BitDepth(2).apply(arr)  # 2 levels -> {0, 1}
    assert set(np.unique(out)) <= {0.0, 1.0}


def test_chain_composes_and_from_gene_drops_noops() -> None:
    arr = _img()
    chain = ShaderChain([GaussianBlur(1.0), BitDepth(4)])
    assert chain.apply(arr).shape == arr.shape
    # A fully-transparent gene (no blur/mask, full bit-depth) is an identity chain.
    sharp = chain_from_gene(LensGene(modality="depth", blur=0.0, mask=0.0, bit_depth=256, crop=7))
    assert np.array_equal(sharp.apply(arr), arr)
