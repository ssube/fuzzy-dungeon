# Fuzzy Dungeon: Goal-Driven Representation Transfer through a Population of Fallible Lenses

*A methods paper / technical report for the Fuzzy Dungeon testbed.*

## Abstract

We study **representation transfer** under a simple but unusual training signal: a trainable
module — the *conveyor* — sits between a world and the agents that act in it, and is selected not
by any reconstruction or task loss of its own, but by **how useful its output is to a heterogeneous
population of agents pursuing different, sometimes opposing goals**. We instantiate this in a
Dungeon-Keeper-shaped world built on an Entity-Component-System (ECS): scripted and reinforcement-
learning heroes perceive the world only through conveyors that re-express ground-truth state into a
chosen modality (keyword text, JSON, natural-language prose, a color-index map, an integer
surroundings map, a purpose mask, a depth field, a stigmergic traversal heatmap, and — as a planned
rung — a diffused image). Each agent learns a
**trust** distribution over the available conveyors as part of its policy; a conveyor's fitness is
the trust-weighted return it earned across the agent population, `F_j = Σ_i w_ij · R_i`. We
formalize every channel as a **fallible lens** whose genome encodes its *bandwidth and fidelity*
(what to include, how much to blur/mask/quantize, how fast to forget), and we evolve those genomes
across generations. The central bet is that a representation forced to be useful across conflicting
goals is pressured away from goal-specific shortcutting and toward something like fidelity, balance,
or "consensus reality." This report describes the formulation, the mechanism that makes learned
trust *mean* usefulness (convex attention over channels), the two coupled training loops, the
stigmergic shared-memory lens, and the falsifiability apparatus (cross-goal transfer, per-layer
ablation) the claim requires. We treat emergent phenomena such as **superstition** (path-dependent
self-confirming biases) as quantities to *observe*, not to engineer. The system is a small-scale,
fully reproducible proxy: every observation is a pure function of world-state and genome, so a
generation snapshot recreates exactly what each agent saw.

## 1. Introduction

Modern perception-to-action pipelines increasingly insert a *learned representation* between raw
state and a downstream policy. The usual training signal for that representation is either
self-supervised (reconstruct the input) or task-coupled (minimize one agent's loss). Both have a
failure mode: the representation can collapse toward *shortcuts* — encodings that serve the one
objective in front of it while discarding world structure that objective happens not to need.

We ask a different question: **what does a representation become if it is trained only on its
aggregate usefulness to many agents with different goals?** Intuitively, a lens that wants to be
trusted by a slayer (who needs to find monsters), a looter (who needs to find treasure), and a
survivor (who needs to avoid danger) cannot collapse into any one of their answers; to score well
in aggregate it must surface the *union* of decision-relevant structure. If that intuition holds,
heterogeneous-agent usefulness is a cheap proxy pressure toward fidelity — without a fidelity label.

The Fuzzy Dungeon is a testbed for this question. It is deliberately small (a fixed tile grid,
a handful of entities) so that the *mechanism* can be studied in isolation and every run is
reproducible. The contributions of this report are:

1. A **fallible-lens formulation** in which every observation channel — prose, image, or memory —
   is a first-class trainable entity whose genome is its *bandwidth/fidelity*, and which is
   trust-weighted and evolutionarily selected on the same footing (§3, §5).
2. A **convex trust-attention** mechanism over channels that makes a learned trust weight *mean*
   "this source helped me," and therefore makes the conveyor-fitness aggregate `F_j` meaningful
   (§4).
3. Two coupled training loops — a fast inner RL loop that learns policy-and-trust, and a slow outer
   evolutionary loop that selects conveyor genomes by trust-weighted return — with generations
   realized as ECS world snapshots (§5).
4. A **stigmergic memory lens**: a shared, success-weighted traversal map written by the whole
   population's history and read by every new agent, exposing the consensus-vs-superstition tension
   as a tunable knob (decay/blur/noise) rather than a hidden artifact (§6).
5. A **falsifiability apparatus** — cross-goal transfer and per-layer ablation — required before any
   claim about emergent fidelity is admissible (§7).

## 2. Background and Hypotheses

We adopt the framing of four components: a **world** (ECS ground truth), a **conveyor** (trainable
`world_state → representation`), an **agent** (RL policy whose observation head matches the
conveyor's output modality), and a **selection signal** that trains conveyors on aggregated agent
usefulness. Two hypotheses motivate the design:

- **H1 (compression/triage).** A bandwidth-limited representation forced to be *actionable* triages
  world state toward decision-relevant information. Bandwidth is a first-class, tunable constraint
  (token budget, bit depth, crop size, forgetting rate).
- **H2 (trust-weighted fidelity from heterogeneity).** Aggregating the trust that many *heterogeneous*
  agents place in a representation selects for fidelity of world state, because a representation
  useful to opposing goals cannot collapse into serving one goal.

These are hypotheses, not assumptions. In particular, an attractive *failure* mode —
**superstition**, where early accidental successes get reinforced into self-confirming biases — is
explicitly something the apparatus must be able to *detect*, never a target.

## 3. The fallible-lens formulation

The conceptual core of the system is a single, uniform abstraction. Let the world state at time `t`
be `s_t`. A **lens** `ℓ` with genome `g_ℓ` is a deterministic renderer

```
c_ℓ,t = render_ℓ(s_t, g_ℓ)
```

producing one **channel** `c` in some modality. There is exactly one class of lens; modalities
differ only in their renderer and in the genome's degrees of freedom:

| Family | Channel(s) | Genome (bandwidth/fidelity) | Renderer |
| --- | --- | --- | --- |
| Text | `text` (keyword word-list), `json` (raw slice), `prose` (natural language) | emphasis over kinds, perception radius, entity cap, token budget; `modality` selects the rung | gather an emphasis-prioritized slice of nearby entities; render to keywords, JSON, or — for `prose` — feed the slice to a language model |
| Vision | `colormap` (top-down segmentation), `indexed` (integer surroundings), `purpose` (blocking/interactive/danger/loot), `depth` (distance-to-wall) | a *shader chain*: blur σ, border mask, bit-depth; egocentric crop size | rasterize an egocentric crop from ground truth, then apply the shaders where applicable |
| Memory | `heatmap` (success-weighted traversal map) | decay rate, blur, noise; crop size | read the shared map (§6), degrade by the genome |

Three properties follow from this uniformity:

- **Fallibility is the genome.** A blurry, masked, low-bit vision lens conveys *less* and may
  mislead; an aggressively forgetting memory lens loses real structure; a tight-budget prose lens
  drops detail. "Bandwidth/fidelity" is not a fixed hyperparameter but the evolvable trait under
  selection. This is the literal implementation of H1's bandwidth constraint and of the
  perception-fidelity *lens knob*: we can warp how an agent perceives without changing the
  underlying information ("warp the lens, not the dungeon").
- **No lens is privileged.** Image and memory channels are not trusted ground truth bolted onto a
  prose pipeline; they are lenses in the same population, trust-weighted and scored identically.
  "Vision and memory are fallible too."
- **The storyboard/draw split.** For prose and (in the planned diffusion rung) image, rendering
  factors into a *storyboard* — the deterministic, genome-controlled selection of what to depict —
  and a *draw* stage — an expensive renderer (a language model; a diffusion model) that paints the
  storyboard. Early phases keep the draw stage fixed and put the trainable conveyance in the
  storyboard (allocation), the most constrained and stable starting point.

## 4. Trust as convex attention over channels

An agent does not receive one channel; it receives the **stack** of active channels and must learn
how much to rely on each. We encode each channel to a common feature space — text channels via a
fixed hashed n-gram encoder, image channels via small per-modality convolutional heads — yielding
features `f_1, …, f_n ∈ ℝ^d`, one per active channel. The agent holds a learnable logit vector
`θ ∈ ℝ^n`; trust is its softmax,

```
w = softmax(θ),     Σ_j w_j = 1,     w_j ≥ 0,
```

and the combined state fed to the action head is the **convex combination**

```
z = Σ_j w_j · f_j ,     logits = MLP(z).
```

The choice of a convex *sum* (rather than concatenation) is the load-bearing design decision: with
a fixed unit weight budget, spending trust on an uninformative or constant channel *dilutes* the
state-discriminative signal the policy needs to separate actions, so the policy-gradient pushes
trust toward channels that actually help. This is what makes a learned `w_j` *mean* "channel `j` was
useful to me." We verify the mechanism directly: given one informative channel and one constant
channel (in either modality), a few gradient steps move trust onto the informative one. Crucially,
the *same* softmax spans text and image channels, so "which conveyor to believe" and "which lens to
believe" are one mechanism — trust extends across modalities by construction.

## 5. The two coupled loops

**Inner loop (fast).** Conveyor genomes are fixed; an agent learns a policy and a trust vector by
REINFORCE. For agent `i` with episodic return `R_i` and trust `w_i`, the policy maximizes `R_i`
(the trust weights are part of the policy and learn to up-weight sources that correlate with
reward). Reward is **goal-conditioned**: each agent `Wants` a concrete, query-answerable goal —
`kill ≥ k`, `loot ≥ m`, or `survive ≥ T` — with shaping toward that goal's objective and a terminal
bonus when its predicate is satisfied. The agent observation head matches the channel modalities
(text encoder for `text`/`json`/`prose`; CV heads for `colormap`/`indexed`/`purpose`/`depth`/`heatmap`).

**Outer loop (slow).** Conveyor fitness aggregates trust-weighted success across the heterogeneous
agent set,

```
F_j = Σ_i w_ij · R_i ,
```

normalized across the conveyor population. Because the agent set is heterogeneous (and, in the
planned adversarial variant, opposing), `F_j` cannot be maximized by serving one goal well; the
conveyor that wins is the one trusted across the goal spectrum — the operationalization of "tends
toward truth/balance." Selection is per-genome-pool truncation: within each lens family (text,
vision, memory) the top half by `F_j` survive and their genomes are mutated (Gaussian jitter on
continuous traits, discrete steps on caps) to refill the pool. A **generation is a world snapshot**:
the entire graph — conveyor genomes, the `Wants`/`Trusts` edges, per-cohort returns, and the shared
memory map — round-trips through serialization, giving free checkpointing and replay.

The graph *is* the data model. Everything *wanted* or *trusted* is a real entity: goals are entities
heroes `Want`; conveyors are entities heroes `Trust` with a learned edge weight `w_ij`; `F_j` is read
straight back off those edges. There is no out-of-band fitness table.

## 6. The stigmergic memory lens

The `heatmap` channel is not mere instrumentation fed back as input — it is the consensus-reality
mechanism made literal. It is a single shared map, written by the whole population's history (each
cohort deposits return-weighted mass on the cells it visited) and read by every new agent, exactly
the ant-pheromone / stigmergy pattern. This is powerful and dangerous in the same way: it can
encode genuine consensus about good routes, and it can **lock in superstition through
path-dependence** — if early agents happen to succeed on the left path, the map reinforces a
left-bias for everyone after, and the bias self-confirms.

We therefore make memory a *fallible lens with a genome*: a per-generation **decay** (forgetting)
rate, plus optional blur and noise, all evolvable. The decay rate is the explicit knob on the
consensus↔superstition trade-off, but it is bounded to a slow band so useful path history persists:
weak forgetting entrenches whatever happened first; strong forgetting discards real structure.
Because the heatmap is just another lens, it is included in the
ablation arm (agents with vs. without it) and its trust weight is recorded per goal, so its
contribution — helpful consensus or entrenched superstition — is *measured*, not assumed.

## 7. Falsifiability: measuring fidelity without a fidelity label

A claim about emergent fidelity is only admissible with a goal-agnostic measurement. We implement
two:

- **Cross-goal (goal-swap) transfer.** Train an agent and its trust under goal `G1` against a frozen
  lens stack; evaluate the *unchanged* policy under a held-out goal `G2`. A lens that encoded only
  `G1`'s answers transfers poorly; one that surfaced shared world structure lets the swapped-goal
  agent still behave sensibly. Higher transfer ⇒ more goal-agnostic fidelity.
- **Per-layer ablation sweep.** Train fresh cohorts under several channel subsets (text-only, +color
  map, +depth, +heatmap, all) and report return per subset — the controlled perception↔agency test
  for *which* channel helps *which* goal.

A third candidate, **probe recoverability** (can a held-out probe recover unrequested true facts —
monster positions, locked status — from the representation?), is identified as the natural next
metric and left for future work. Superstition is observed through these instruments (e.g., whether
heatmap access concentrates paths or raises return variance), never asserted by a test.

## 8. The ECS substrate and reproducibility

The world is an Entity-Component-System. Components are immutable typed records; entity *kind* is
decided by which marker components an entity carries, not by string labels. The simulation is a
small ordered pipeline of systems (a scripted/RL controller writes an `Intent`; movement and combat
act on it). Two consequences matter for this work:

- **Recreate, don't store.** Because every channel is a pure function of `(world-state, genome)` and
  the genomes plus the memory map live in the generation snapshot, the canonical record of "what
  each agent saw" is just the snapshot, the per-episode seed, and a small content-addressed cache
  of the one non-deterministic renderer (the language model). Any channel — pixels included — is
  recomputed on demand rather than stored. A determinism contract (the same world-state renders the
  same channel) makes the genomes, not stored pixels, the record.
- **Determinism is earned.** Order-sensitive systems must resolve in a stable, cross-process key
  (position), not in hash-dependent entity-iteration order; otherwise the trajectory — and the RL
  signal and the replay — silently diverge between runs.

## 9. Throughput and the cost of high-fidelity rungs

The cheap channels (keyword text, JSON, color map, depth, heatmap) are effectively free to render
per tick; the expensive rungs are the *draw* stages — a language model for `prose`, and a diffusion
model for the planned `diffused` rung. The system is designed so that training runs mostly on the
cheap channels, and the expensive renderers are invoked behind a swappable seam, with
content-addressed caching on the deterministic storyboard so repeated situations cost one call.
This keeps a per-tick language-model `prose` lens tractable and keeps the diffusion rung optional;
when enabled, diffusion is routed through a node-graph engine so the specific model and workflow
stay swappable without touching the rest of the system.

## 10. Limitations

- **Scale.** The dungeon is a deliberately tiny proxy. Whether heterogeneous-agent usefulness scales
  as a fidelity pressure in complete-information, world-modeling-complete domains is exactly the open
  question the proxy is meant to probe cheaply, not to settle.
- **RL variance.** REINFORCE on a small arena is high-variance; reported behaviors are about
  *machinery and pressure*, not tuned performance numbers.
- **Stubbed high-fidelity rung.** The diffusion (`diffused`) channel is a stub in the current phase;
  the storyboard/draw seam and the cheap rungs are built and exercised, the diffusion model is not
  yet wired.
- **Single-team selection.** Only heroes are agents in the current phase; monsters are scripted. The
  strongest form of H2 — opposing teams drawing from one conveyor pool — is the adversarial variant
  and remains future work.

## 11. Future work

- Wire the diffusion rung through the node-graph engine and walk the full fidelity ladder (solid
  color → prose → diffused color → high-fidelity render), holding ground-truth information fixed
  while perceptual fidelity varies.
- Add **probe recoverability** and an explicit **superstition** metric keyed to heatmap path-
  dependence.
- The **adversarial** variant: heroes and monsters both as RL agents drawing conveyors from a shared
  pool, the sharpest test of whether serving opposing goals pushes representations toward balance.
- Make the storyboard itself trainable (spatial-semantic prioritization) and compare constrained
  regional diffusion against unbounded diffusion and a plain learned `world → image` baseline.

## 12. Conclusion

The Fuzzy Dungeon reframes representation learning as a *market of fallible lenses*: many
trust-weighted channels, each with an evolvable bandwidth/fidelity genome, selected by their
aggregated usefulness to agents who disagree about what they want. The formulation unifies prose,
vision, and memory under one mechanism; makes trust mean usefulness via convex attention; and builds
in the falsifiability the central claim requires. It is a small, reproducible instrument for a large
question — whether usefulness-across-disagreement is a usable proxy for fidelity — and a substrate
on which the adversarial, higher-fidelity, and probe-based extensions can be run without re-architecting.

---

*See [`docs/architecture.md`](architecture.md) for the developer-facing architecture, genetics, and
extension points, and [`dungeon.md`](../dungeon.md) for the original design specification.*
