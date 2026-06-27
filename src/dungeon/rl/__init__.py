"""Phase 1 RL: heroes that learn to clear the dungeon through the prose lens.

``encode``/``env`` are torch-free (prose in, prose out); ``policy``/``reinforce``
pull in torch, so import those only when actually training. Nothing here is imported
by the base simulation.
"""
