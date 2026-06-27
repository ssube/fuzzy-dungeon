"""The high-fidelity ``diffused`` rung — a ComfyUI-shaped seam, stubbed this phase.

When enabled, the draw stage runs through **ComfyUI**: the deterministic ``colormap`` storyboard
becomes the conditioning image for a Comfy workflow node-graph POSTed to a Comfy endpoint, and the
returned image is the channel. That keeps the diffusion model swappable behind the graph. This
phase ships only the seam — ``enabled`` is ``False`` and ``render`` returns ``None`` — so the
cheap layers train without a running Comfy, and there is deliberately no alternate backend.
"""

from __future__ import annotations

import numpy as np


class ComfyUIClient:
    """Client for a ComfyUI server. Disabled until a real endpoint/workflow is wired in."""

    def __init__(self, endpoint: str | None = None, *, enabled: bool = False) -> None:
        self.endpoint = endpoint
        self.enabled = enabled

    def build_workflow(self, storyboard: np.ndarray) -> dict:
        """The Comfy node-graph that paints ``storyboard`` (the colormap) into an image.

        Returns the graph dict that would be POSTed to ``{endpoint}/prompt``. Kept as the single
        place the workflow lives, so swapping img2img / regional / Flux never touches the harness.
        """
        return {
            "_comfyui_workflow": True,
            "storyboard_shape": list(storyboard.shape),
            # nodes: storyboard -> conditioning -> sampler -> decode -> save (filled when wired)
            "nodes": {},
        }

    def render(self, storyboard: np.ndarray) -> np.ndarray | None:
        """Diffuse the storyboard into an image via Comfy, or ``None`` while disabled (stub)."""
        if not self.enabled:
            return None
        raise NotImplementedError("ComfyUI diffusion not wired; build_workflow defines the seam")


class DiffusedLayer:
    """The ``diffused`` image channel. A stub that yields nothing until Comfy is enabled."""

    def __init__(self, client: ComfyUIClient | None = None) -> None:
        self.client = client or ComfyUIClient()

    def render(self, storyboard: np.ndarray) -> np.ndarray | None:
        return self.client.render(storyboard)
