"""Image post-processing shaders — the vision lens's bandwidth/fidelity knob.

A composable chain applied to a rendered image channel *before* the agent's CV head, so we can
warp perceptual fidelity (blur, occlude, reduce bit-depth) without touching ground-truth content
— "warp the lens, not the dungeon." The chain a vision conveyor applies *is* its
:class:`~dungeon.components.LensGene`, so a blurry/masked/low-bit lens is a genuinely *fallible*
view the agent must learn how much to trust. All shaders operate on channel-last ``[H, W, C]``
float arrays and preserve shape.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from dungeon.components import LensGene


@runtime_checkable
class Shader(Protocol):
    """A shape-preserving image transform."""

    def apply(self, arr: np.ndarray) -> np.ndarray: ...


class Identity:
    """No-op lens (perfect fidelity)."""

    def apply(self, arr: np.ndarray) -> np.ndarray:
        return arr


class GaussianBlur:
    """Separable gaussian blur; ``sigma <= 0`` is a no-op. Models out-of-focus vision."""

    def __init__(self, sigma: float) -> None:
        self.sigma = sigma

    def _kernel(self) -> np.ndarray:
        radius = max(1, int(round(self.sigma * 3)))
        x = np.arange(-radius, radius + 1, dtype=np.float32)
        k = np.exp(-(x**2) / (2.0 * self.sigma**2))
        return k / k.sum()

    def apply(self, arr: np.ndarray) -> np.ndarray:
        if self.sigma <= 0.0:
            return arr
        kernel = self._kernel()
        out = arr.astype(np.float32, copy=True)
        # Convolve along rows (axis 1) then columns (axis 0), per channel, with edge padding.
        for axis in (1, 0):
            out = np.apply_along_axis(
                lambda m: np.convolve(np.pad(m, len(kernel) // 2, mode="edge"), kernel, "valid"),
                axis,
                out,
            )
        return out


class Mask:
    """Occlude a border ring of the frame; ``fraction`` of the half-extent is blacked out.

    Models a restricted field of view / peripheral loss. ``fraction <= 0`` is a no-op.
    """

    def __init__(self, fraction: float) -> None:
        self.fraction = fraction

    def apply(self, arr: np.ndarray) -> np.ndarray:
        if self.fraction <= 0.0:
            return arr
        k = arr.shape[0]
        ring = int(round(min(0.99, self.fraction) * (k // 2)))
        if ring <= 0:
            return arr
        out = arr.astype(np.float32, copy=True)
        out[:ring, :] = 0.0
        out[-ring:, :] = 0.0
        out[:, :ring] = 0.0
        out[:, -ring:] = 0.0
        return out


class BitDepth:
    """Quantize values to ``levels`` bins in ``[0, 1]`` — coarser color/depth = less bandwidth.

    ``levels <= 1`` collapses to a single value; ``levels >= 256`` is effectively a no-op.
    """

    def __init__(self, levels: int) -> None:
        self.levels = levels

    def apply(self, arr: np.ndarray) -> np.ndarray:
        if self.levels >= 256:
            return arr
        steps = max(1, self.levels - 1)
        return np.round(np.clip(arr, 0.0, 1.0) * steps) / steps


class ShaderChain:
    """Apply shaders left to right."""

    def __init__(self, shaders: list[Shader]) -> None:
        self.shaders = shaders

    def apply(self, arr: np.ndarray) -> np.ndarray:
        for shader in self.shaders:
            arr = shader.apply(arr)
        return arr


def chain_from_gene(gene: LensGene) -> ShaderChain:
    """Build the lens's shader chain from its gene, dropping no-op stages."""
    shaders: list[Shader] = []
    if gene.blur > 0.0:
        shaders.append(GaussianBlur(gene.blur))
    if gene.mask > 0.0:
        shaders.append(Mask(gene.mask))
    if gene.bit_depth < 256:
        shaders.append(BitDepth(gene.bit_depth))
    return ShaderChain(shaders or [Identity()])
