"""Phase 2 — trust weighting + heterogeneity.

The two coupled loops: an inner RL loop where a hero learns a policy *and* a trust weighting
over a shared pool of conveyors, and an outer evolutionary loop that aggregates trust-weighted
success into conveyor fitness ``F_j = Σ_i w_ij·R_i`` and evolves the population across
generations. Conveyors, goals, and hero-delegates are all ECS entities; the graph (``Wants``
/``Trusts`` edges + ``ConveyorGene`` components) is the canonical, snapshotted state.
"""
