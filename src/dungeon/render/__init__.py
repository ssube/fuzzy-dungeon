"""The renderer: ECS ground truth → cheap, aligned, egocentric image layers.

Every layer here is a pure function of ``(world-state, gene)`` and produces a numpy array the
agent's CV head consumes. The layers are the spec's image-modality channels (the storyboard
``colormap``, the integer ``indexed`` field, the semantic ``purpose`` mask, the geometric
``depth`` field, the stigmergic ``heatmap``); a Comfy-shaped
``diffuse`` stub holds the place of the high-fidelity rung. Because each layer is a pure render,
no pixels need to be stored — a saved generation snapshot recreates any of them on demand.
"""
