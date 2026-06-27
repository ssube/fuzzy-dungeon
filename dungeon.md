# Fuzzy Dungeon: Goal-Driven Representation Transfer in a Multi-Agent ECS World

*A spec distilled from the Page Kelly / Sean Sube design conversation, written to be built.*

## TL;DR

We are building a testbed where a **trainable model sits between the world and the agents that act in it**, and is itself trained on how *useful* its representations are to those agents. The world is an Entity-Component-System (ECS); agents are RL policies; the thing in the middle ("the conveyor") re-expresses world state into some modality (prose, image, depth buffer, boxes) that agents must consume. Crucially, multiple agents with *different and sometimes opposing goals* share the same world and are forced through the same representation layer. The conveyor's fitness is the aggregated, trust-weighted preference of those heterogeneous agents.

The bet: a representation forced to be useful across many conflicting goals is pressured away from goal-specific shortcutting and toward something like fidelity, balance, or "consensus reality." We test it in a Dungeon-Keeper-shaped world (heroes, monsters, one fixed dungeon) trained Trackmania-style across generations.

## The two hypotheses we're actually testing

1. **Representation transfer driven by agency.** A representation can be trained purely on its adaptive utility to a goal space — i.e., reinforced by how well an agent using it succeeds — rather than on any direct reconstruction or labeling objective.

2. **Fuzzy, trust-weighted fidelity from heterogeneous agents.** If you aggregate the trust that many heterogeneous agents place in a representation (heterogeneous = same world state, different/opposing goals), that aggregate selects for fidelity of world state. A representation useful to opposing goals tends toward truth/balance because it can't just collapse into serving one goal.

Everything below is the scaffolding to make those two claims falsifiable.

## The Model-View-Projection framing (the load-bearing metaphor)

Sean's key reframe: this is the graphics pipeline applied to cognition.

```
3D graphics:   model space  --MVP transform-->  viewer/screen space
This system:   world (ECS)  --conveyor------->  agent space (observation)
```

- **World space** = the ECS world state (ground truth, typed).
- **Conveyor** = the projection. `world -> model -> projection`. It can be `ECS -> prose`, `ECS -> txt2img image`, `ECS -> depth buffer`, `ECS -> boxes`. Swap the projection target freely; that swap *is* the "transfer of representation."
- **Agent space** = whatever the agent observes and acts on.

The whole experiment is: warp the projection (the lens), not the dungeon, and see how perception shapes agency — and vice versa.

## The four components of the system (Page's formalization)

1. **Conveyor** — trainable parameters that perform a transfer of representation: `world_state -> representation` in some modality.
2. **Agent** — trainable parameters reinforced toward a goal, with an observation mechanism whose input type matches the conveyor's output modality.
3. **Environment** — a world where multiple instances of (2) have interactive / overlapping / opposing goals.
4. **Indirect, preference-aggregating loss** — each agent is offered *n > 1* representations and learns a weighting (trust) over them as part of its RL; the aggregate of those weights across all agents is the fitness the conveyor is trained against.

## Concrete instantiation: the dungeon

This is the MVP world. It is deliberately Dungeon Keeper × "Training an unbeatable AI in Trackmania."

- One **fixed dungeon**: same layout, same monster placements, same treasure. We do not vary the map. We vary the lens.
- **Heroes** (one population of RL agents) spawn and try to clear it: kill monsters, grab treasure, survive.
- **Conveyors** (population of representer models) give each hero its situational information/goals in some modality.
- A hero's **outcome** (monsters killed, health remaining, treasure, survival) feeds two training signals:
  - The hero's own policy (standard RL).
  - The conveyor's fitness, *weighted by how much that hero trusted that conveyor's information* — "how many heroes trusted it, and to what degree."
- **Adversarial variant**: drop heroes *and* monsters into the same dungeon. Monsters are RL agents too, drawing their representations from the **same pool of conveyors**. Now the conveyor must serve opposing goals simultaneously.

### Expected first failure mode (this is a feature)

Early generations should produce **superstition**: a conveyor `B'` that always says "take the left path" regardless of state. Heroes that trust it die. In a well-designed loop, `B'` earns low aggregated preference and does not propagate to the next generation — it becomes the counter-example that validates the selection pressure is real. If superstition *persists* and propagates, the fitness signal is broken; that's our first debugging target.

## Tech stack

| Layer | Choice | Why |
| --- | --- | --- |
| World / ECS | **Relics** (`ssube/relics`) | Python ECS with graph-database semantics: edges are first-class and carry data (e.g. `trust_level`), so `Character -Wants-> Goal` and weighted-trust edges are native. Has tile-grid (dungeon), spatial index (proximity queries), procedural prefabs (random heroes), named snapshots = "relics" (generations), websocket sync (clients/viewers), observers (event hooks for logging). |
| Tensor / RL | **PyTorch** | Relics is Python, so the world↔learning glue is in-process. No serialization boundary required for the RL harness. |
| Conveyor (prose) | LLM (start small/local; later mixture-of-OSS rivaling Fable-tier) | `world -> prose` is the dummy-simple first modality. Relics already has precedent: serialize structured events to JSON / `key: value` lines, hand to an LLM to render prose. |
| Conveyor (image) | txt2img or a spatial/CNN head | The richer modality-transfer test: `world -> prompt -> image`, or directly `world -> image`. Pass image + (optionally) depth buffer + text to agents. |
| Agent observation | text encoder and/or CV adapter | Matches the conveyor's output modality (Component #2 constraint). |
| Viz | matplotlib / web client | Ant-trail path diagrams, death heatmaps, paths colored by which conveyor a hero listened to, low-res "movies of their deeds." |

Why Relics specifically over rolling our own or going C++/flecs: edges-with-data and the graph query builder map directly onto the goal-alignment math below, and the snapshot/persistence model gives us free generation checkpointing. flecs is the grandaddy and great for a realtime 3D world, but this POC wants graph structure and tolerates low realtimeness — Relics wins on fit. (bunnyland would work and has all the clients, but an ant/dungeon sim on bare Relics is the leaner POC.)

## Data model (Relics terms)

Build the legos: a trait many things can have becomes its own component (the "Locked" lesson from zombie-game — locked started as a door property, became its own component once containers existed).

```python
from pydantic.dataclasses import dataclass
from relics import Component, Edge

# --- Components (typed traits) ---
@dataclass
class Position(Component): x: float; y: float
@dataclass
class Health(Component): current: int; maximum: int
@dataclass
class Team(Component): team_id: str           # "heroes" / "monsters"
@dataclass
class Agent(Component): policy_id: str         # which RL policy drives this entity
@dataclass
class Treasure(Component): value: int
@dataclass
class Locked(Component): pass                  # its own component, not a door field

# --- Edges (first-class relationships, carry data) ---
@dataclass
class Wants(Edge):                             # Character -Wants-> Goal
    intensity: float = 1.0
@dataclass
class Trusts(Edge):                            # Agent -Trusts-> Conveyor
    weight: float = 0.0                        # the learned preference; aggregated => conveyor fitness
```

Goal modeling:
- A goal is its **own entity**, not a string buried on the character — because when multiple characters want the same goal, that shared goal is one entity they both edge into.
- **Goal alignment is the shape of the `Wants` graph.** Two agents pointing `Wants` at the same goal entity are fully aligned (it's literally the same node). Partial overlap = partially shared subgraph. Opposition = goals whose satisfaction conditions are mutually exclusive over the same world state. Alignment↔opposition is a continuum (Page: modelable as a complex/circular number — magnitude = relevance, phase = alignment), and it's exactly the continuum the conveyor has to span.

## The conveyor (representation transfer)

Interface, simplest form (the `toPrompt`/`toBox` pattern):

```python
class Conveyor:
    def project(self, world, observer_entity) -> Representation:
        # gather the observer-relevant slice of world state,
        # re-express it in the target modality (prose | image | boxes | depth | ...)
        ...
```

Two design pressures that must both be present, or the experiment is hollow:

1. **Bandwidth constraint** (compression pressure). Cap the representation — token budget, image resolution, number of boxes. Forces prioritization of *actionable, relevant* information. Without a cap, there's nothing to learn.
2. **Multi-goal service** (anti-shortcut pressure). Because the same conveyor serves heterogeneous goals, it can't collapse into pre-chewed goal answers; it's pushed to represent the *union* of information relevant across goals. This is the mechanism that's supposed to bend the representation toward fidelity rather than toward "just do the agent's planning for it."

The conveyor must be **trainable**. In the bunnyland-style prose path today the LLM is fixed; here it has to take a gradient or selection signal.

## The agents (RL)

- Standard RL policy (start with whatever's cheap; the planning/action split is worth adopting — separating a "planning" stage from an "action" stage improved performance even with old models, and maps cleanly to a `GoalComponent` + an action policy).
- Observation modality **must match** the conveyor output (Component #2).
- Each agent is offered **n > 1 representations** per decision (e.g. from several conveyors, or several modalities) and maintains a **trust weight per source** — stored as the `weight` on its `Trusts` edges, learned as part of RL. "Did this source's information, when I leaned on it, lead to reward?"

## The two coupled training loops

```
Inner loop  (fast):  fix conveyors -> agents do RL in the env -> learn policy + Trusts weights
Outer loop  (slow):  aggregate Trusts x outcome across agents -> conveyor fitness -> evolve/train conveyors -> next generation
```

### Reward and fitness (implementable form)

For agent *i* with environment reward `R_i` (monsters killed, health remaining, goal reached) and learned trust weight `w_ij` on conveyor *j*:

- **Agent objective:** maximize `R_i` (the trust weights `w_ij` are part of the policy and learn to up-weight sources that correlate with reward).
- **Conveyor fitness:** `F_j = Σ_i (w_ij · R_i)`, normalized across the conveyor population. A conveyor is rewarded for being *trusted by agents who then succeeded*, summed over a heterogeneous agent set.

Because the agent set is heterogeneous (and, in the adversarial variant, opposing), maximizing `F_j` cannot be achieved by serving one goal well; the conveyor that wins is the one trusted across the goal spectrum. That is the operationalization of "tends toward truth/balance."

### Optimization method

Start **population-based / evolutionary** for the conveyor, not gradient-through. The path from conveyor output to reward crosses non-differentiable boundaries (sampling text, txt2img, full env rollout), exactly like the Trackmania/Dungeon-Keeper "didn't survive, didn't reproduce" framing. Conveyors with low `F_j` don't propagate. Keep gradient-based conveyor training as a later option for fully-differentiable modalities (e.g. box/vector output) where the trust weight can backprop into the projection.

Generations = Relics named snapshots (`save_relic(world, f"gen_{n}", ...)`), giving free checkpointing and replay.

## Build phases

**Phase 0 — World stands up.** Relics dungeon: tile-grid map, heroes + monsters as entities, `Position/Health/Team/Treasure/Locked`, a `MovementSystem`/`CombatSystem`, scripted (non-learning) agents. Deliverable: a dungeon that runs to completion and logs outcomes. *Sean's rule: you learn the world by implementing it — expect the component taxonomy to shift here.*

**Phase 1 — Single conveyor, single modality, single goal.** One prose conveyor with a token cap; one hero goal type; agents consume prose and do RL. Deliverable: heroes that improve at clearing the dungeon through the prose lens. No trust yet.

**Phase 2 — Trust weighting + heterogeneity.** Multiple conveyors, `Trusts` edges with learned weights, heterogeneous hero goals. Implement `F_j = Σ w_ij R_i` and the outer evolutionary loop. Deliverable: superstition appears in early gens and gets selected out. This is the first real test of Hypothesis 1 + 2.

**Phase 3 — Modality transfer.** Add the image path (`world -> prompt -> image`, pass prompt + image, optionally depth buffer). Compare lenses: prose vs txt2img vs depth vs boxes. Deliverable: does richer/transferred representation change agency, and does competition make a modality "richer and more broadly useful"?

**Phase 4 — Adversarial.** Heroes and monsters in one dungeon, both drawing conveyors from a shared pool. Deliverable: the core claim — does serving opposing goals push the representation toward balance/fidelity, and can we measure it?

## Instrumentation

Wire these from Phase 0 via Relics observers (`OnComponentAdded[Dead]`, custom `EntityDied` events, etc.):

- Ant-trail path diagrams of where agents went.
- Heatmaps: where heroes died, where monsters died, where treasure was taken.
- Paths/agents **colored by which conveyor they trusted most** — the money visualization for "did fidelity emerge."
- Per-generation `F_j` curves; trust-weight distributions; survival/clear rates.
- Low-res "movies of their deeds" for qualitative read.

## How we'd know "truth/balance" emerged (measurement, not vibes)

We need a fidelity metric independent of any single goal, or the central claim isn't testable. Candidates to pin down before Phase 2 ships:
- **Cross-goal transfer:** train a conveyor under goal set G1, freeze it, measure naive agent performance under unseen goal set G2. Higher transfer = more goal-agnostic fidelity.
- **Probe recoverability:** can a held-out probe recover true world-state facts (monster positions, locked status) from the representation? Rising recoverability of *unrequested* facts under competition supports the fidelity claim.
- **Robustness to goal swap:** swap an agent's goal at test time without changing the conveyor; graceful performance = the lens encoded shared structure, not one goal's answer.

## Open questions / parked experiments

- **Randomness:** does giving agents access to randomness produce better agents, and does that differ between cooperation and competition? (Separate adversarial RL experiment, runs naturally on this harness.)
- **Complete-information / world-modeling-complete domains:** Page's worry — full fidelity may only improve with foundation-model-scale resources, since general any2any models are already enormous. The conveyor's value proposition is that goal-directed *filtering/triage* + narrow-band actionable consensus reality may break plateaus without that scale. The dungeon is the cheap proxy to test whether indirection helps at small scale.
- **Where the projection lives on the muscle-memory↔modeling spectrum:** overfit reflexes ("always go left," twitch responses) are the representation bleeding into the agent's goal-orientation. We want overfitting to cross the reaction↔perception boundary as little as possible. Worth a metric.

## Glossary (their shorthand → meaning)

- **Conveyor** — the trainable representation-transfer model (Component #1); the "projection" in MVP terms; "model B" in the dungeon framing.
- **`B'`** — a degenerate conveyor (e.g. "always left"); the superstition counter-example.
- **Heterogeneous agency** — multiple agents sharing one world state but holding different/opposing goals; the source of the fidelity pressure.
- **Consensus reality** — the shared map that c# Conveyor: Goal-Driven Representation Transfer in a Multi-Agent ECS World

*A spec distilled from the Page Kelly / Sean Sube design conversation, written to be built.*

## TL;DR

We are building a testbed where a **trainable model sits between the world and the agents that act in it**, and is itself trained on how *useful* its representations are to those agents. The world is an Entity-Component-System (ECS); agents are RL policies; the thing in the middle ("the conveyor") re-expresses world state into some modality (prose, image, depth buffer, boxes) that agents must consume. Crucially, multiple agents with *different and sometimes opposing goals* share the same world and are forced through the same representation layer. The conveyor's fitness is the aggregated, trust-weighted preference of those heterogeneous agents.

The bet: a representation forced to be useful across many conflicting goals is pressured away from goal-specific shortcutting and toward something like fidelity, balance, or "consensus reality." We test it in a Dungeon-Keeper-shaped world (heroes, monsters, one fixed dungeon) trained Trackmania-style across generations.

## The two hypotheses we're actually testing

1. **Representation transfer driven by agency.** A representation can be trained purely on its adaptive utility to a goal space — i.e., reinforced by how well an agent using it succeeds — rather than on any direct reconstruction or labeling objective.

2. **Fuzzy, trust-weighted fidelity from heterogeneous agents.** If you aggregate the trust that many heterogeneous agents place in a representation (heterogeneous = same world state, different/opposing goals), that aggregate selects for fidelity of world state. A representation useful to opposing goals tends toward truth/balance because it can't just collapse into serving one goal.

Everything below is the scaffolding to make those two claims falsifiable.

## The Model-View-Projection framing (the load-bearing metaphor)

Sean's key reframe: this is the graphics pipeline applied to cognition.

```
3D graphics:   model space  --MVP transform-->  viewer/screen space
This system:   world (ECS)  --conveyor------->  agent space (observation)
```

- **World space** = the ECS world state (ground truth, typed).
- **Conveyor** = the projection. `world -> model -> projection`. It can be `ECS -> prose`, `ECS -> txt2img image`, `ECS -> depth buffer`, `ECS -> boxes`. Swap the projection target freely; that swap *is* the "transfer of representation."
- **Agent space** = whatever the agent observes and acts on.

The whole experiment is: warp the projection (the lens), not the dungeon, and see how perception shapes agency — and vice versa.

## The four components of the system (Page's formalization)

1. **Conveyor** — trainable parameters that perform a transfer of representation: `world_state -> representation` in some modality.
2. **Agent** — trainable parameters reinforced toward a goal, with an observation mechanism whose input type matches the conveyor's output modality.
3. **Environment** — a world where multiple instances of (2) have interactive / overlapping / opposing goals.
4. **Indirect, preference-aggregating loss** — each agent is offered *n > 1* representations and learns a weighting (trust) over them as part of its RL; the aggregate of those weights across all agents is the fitness the conveyor is trained against.

## Concrete instantiation: the dungeon

This is the MVP world. It is deliberately Dungeon Keeper × "Training an unbeatable AI in Trackmania."

- One **fixed dungeon**: same layout, same monster placements, same treasure. We do not vary the map. We vary the lens.
- **Heroes** (one population of RL agents) spawn and try to clear it: kill monsters, grab treasure, survive.
- **Conveyors** (population of representer models) give each hero its situational information/goals in some modality.
- A hero's **outcome** (monsters killed, health remaining, treasure, survival) feeds two training signals:
  - The hero's own policy (standard RL).
  - The conveyor's fitness, *weighted by how much that hero trusted that conveyor's information* — "how many heroes trusted it, and to what degree."
- **Adversarial variant**: drop heroes *and* monsters into the same dungeon. Monsters are RL agents too, drawing their representations from the **same pool of conveyors**. Now the conveyor must serve opposing goals simultaneously.

### Expected first failure mode (this is a feature)

Early generations should produce **superstition**: a conveyor `B'` that always says "take the left path" regardless of state. Heroes that trust it die. In a well-designed loop, `B'` earns low aggregated preference and does not propagate to the next generation — it becomes the counter-example that validates the selection pressure is real. If superstition *persists* and propagates, the fitness signal is broken; that's our first debugging target.

## Tech stack

| Layer | Choice | Why |
| --- | --- | --- |
| World / ECS | **Relics** (`ssube/relics`) | Python ECS with graph-database semantics: edges are first-class and carry data (e.g. `trust_level`), so `Character -Wants-> Goal` and weighted-trust edges are native. Has tile-grid (dungeon), spatial index (proximity queries), procedural prefabs (random heroes), named snapshots = "relics" (generations), websocket sync (clients/viewers), observers (event hooks for logging). |
| Tensor / RL | **PyTorch** | Relics is Python, so the world↔learning glue is in-process. No serialization boundary required for the RL harness. |
| Conveyor (prose) | LLM (start small/local; later mixture-of-OSS rivaling Fable-tier) | `world -> prose` is the dummy-simple first modality. Relics already has precedent: serialize structured events to JSON / `key: value` lines, hand to an LLM to render prose. |
| Conveyor (image) | **Simplified multi-layer renderer** + **ComfyUI** for the diffusion step | The richer modality-transfer test. A lightweight rasterizer emits aligned layers (color-index map, depth map, success-weighted traversal heatmap) cheaply per tick; ComfyUI runs the optional diffusion rung (img2img/regional/Flux) behind a swappable node graph. Deliberately *not* the older raycast-diffusion pipeline. See the renderer section below. |
| Agent observation | text encoder and/or CV adapter | Matches the conveyor's output modality (Component #2 constraint). |
| Viz | matplotlib / web client | Ant-trail path diagrams, death heatmaps, paths colored by which conveyor a hero listened to, low-res "movies of their deeds." |

Why Relics specifically over rolling our own or going C++/flecs: edges-with-data and the graph query builder map directly onto the goal-alignment math below, and the snapshot/persistence model gives us free generation checkpointing. flecs is the grandaddy and great for a realtime 3D world, but this POC wants graph structure and tolerates low realtimeness — Relics wins on fit. (bunnyland would work and has all the clients, but an ant/dungeon sim on bare Relics is the leaner POC.)

## Data model (Relics terms)

Build the legos: a trait many things can have becomes its own component (the "Locked" lesson from zombie-game — locked started as a door property, became its own component once containers existed).

```python
from pydantic.dataclasses import dataclass
from relics import Component, Edge

# --- Components (typed traits) ---
@dataclass
class Position(Component): x: float; y: float
@dataclass
class Health(Component): current: int; maximum: int
@dataclass
class Team(Component): team_id: str           # "heroes" / "monsters"
@dataclass
class Agent(Component): policy_id: str         # which RL policy drives this entity
@dataclass
class Treasure(Component): value: int
@dataclass
class Locked(Component): pass                  # its own component, not a door field

# --- Edges (first-class relationships, carry data) ---
@dataclass
class Wants(Edge):                             # Character -Wants-> Goal
    intensity: float = 1.0
@dataclass
class Trusts(Edge):                            # Agent -Trusts-> Conveyor
    weight: float = 0.0                        # the learned preference; aggregated => conveyor fitness
```

Goal modeling:
- A goal is its **own entity**, not a string buried on the character — because when multiple characters want the same goal, that shared goal is one entity they both edge into.
- **Goal alignment is the shape of the `Wants` graph.** Two agents pointing `Wants` at the same goal entity are fully aligned (it's literally the same node). Partial overlap = partially shared subgraph. Opposition = goals whose satisfaction conditions are mutually exclusive over the same world state. Alignment↔opposition is a continuum (Page: modelable as a complex/circular number — magnitude = relevance, phase = alignment), and it's exactly the continuum the conveyor has to span.

## The conveyor (representation transfer)

Interface, simplest form (the `toPrompt`/`toBox` pattern):

```python
class Conveyor:
    def project(self, world, observer_entity) -> Representation:
        # gather the observer-relevant slice of world state,
        # re-express it in the target modality (prose | image | boxes | depth | ...)
        ...
```

Two design pressures that must both be present, or the experiment is hollow:

1. **Bandwidth constraint** (compression pressure). Cap the representation — token budget, image resolution, number of boxes. Forces prioritization of *actionable, relevant* information. Without a cap, there's nothing to learn.
2. **Multi-goal service** (anti-shortcut pressure). Because the same conveyor serves heterogeneous goals, it can't collapse into pre-chewed goal answers; it's pushed to represent the *union* of information relevant across goals. This is the mechanism that's supposed to bend the representation toward fidelity rather than toward "just do the agent's planning for it."

The conveyor must be **trainable**. In the bunnyland-style prose path today the LLM is fixed; here it has to take a gradient or selection signal.

## The conveyor as renderer: the storyboard / draw split

This is the visualization architecture, and it's the most important refinement to the image modality. The conveyor is split into two stages — which is the same reasoning/execution (planning/action) split we already like, now applied to *drawing*:

- **Storyboard stage (spatial-semantic reasoning).** Produces a layout: region boundaries (boxes/masks) plus per-region tokens/prompts. This is segmented/regional-diffusion conditioning — "specify region boundaries + tokens-per-region to guide diffusion granularly." Conceptually it's the inverse of semantic segmentation, the same way diffusion image-gen is the inverse of image captioning.
- **Draw stage (execution).** A constrained diffusion process (MultiDiffusion / img2img over the segmentation map) paints the storyboard into a cohesive image.

The crucial design freedom is **where we put the trainable boundary**:

1. **Deterministic storyboard + trainable draw.** Because every entity has a real position and a known name/description in the ECS, the segmentation map can be rendered *deterministically from ground truth*. The trainable conveyance is then purely the degrees of freedom in the diffusion step. This is the most constrained, most stable starting point — the conveyor is "how to render," not "what to show."
2. **Trainable storyboard + fixed draw.** Conveyance lives in spatial-semantic prioritization: what to include, how to allocate region budget, what to emphasize. This is where the bandwidth/compression pressure from the section above bites hardest.
3. **Both trainable.** The general case; reach for it only once 1 or 2 has shown signal.

Page's framing: a conveyor that's "more of a storyboarder than a drawer." Start with the storyboard deterministic on ground truth, and measure the constrained-diffusion conveyor against two baselines: **pure unbounded diffusion** (a single prompt, no regions) and **a plain FCN** (a fully-convolutional net learning world→image directly). The open question is whether the added regional constraints help or hurt agent performance versus those.

### The renderer (simplified, not the old raycast-diffusion pipeline)

We are **not** reusing Sean's raycast-diffusion implementation. That pipeline (surfaces carry a `(color, prompt)` material → fake-3D render → 2D color-index map → img2img) is the conceptual lineage and proves the storyboard/draw split is feasible at 60fps+, but it's heavier than this use-case needs. Instead we build a lightweight rasterizer optimized for one job: **cheaply emitting several aligned input layers per tick** for the RL harness, with diffusion as an optional top layer rather than the core.

Layers the renderer produces straight from ECS ground truth (all cheap, all spatially aligned):

- **Color-index map** — solid colors keyed to entity types ("green = goblin"). The storyboard output.
- **3D depth map** — distance-to-surface from the agent's vantage (the fake-3D / depth-buffer signal). A cheap geometric channel.
- **Success-weighted traversal heatmap** — per-cell, how many prior agents passed through, weighted by how well they did. See the stigmergy note below; this one is special.

Diffusion (the high-fidelity rung) runs **through ComfyUI** regardless of which workflow we settle on — its node graph keeps the diffusion step swappable and decouples the workflow from the model. Whether MultiDiffusion specifically composes with our intended base model (Anima) is an **open implementation question**; because ComfyUI isolates the draw stage behind a graph, that choice can change without touching the rest of the system, and we can fall back to plain img2img or a different regional method if MultiDiffusion doesn't cooperate.

The throughput rule still holds and matters more now that several layers feed the agent: the index/depth/heatmap layers are effectively free, diffusion is the only expensive step, so **train mostly on the cheap layers and render diffusion periodically or at evaluation.**

### Stigmergy: the traversal heatmap is a shared, coevolving map

The success-weighted traversal heatmap is not just instrumentation fed back as an input — it's the consensus-reality mechanism made literal. It's a shared map written by the whole population's history and read by every new agent, exactly the ant-pheromone / stigmergy pattern (and the same data as the ant-trail visualizations). This is powerful and dangerous in the same way:

- It can encode hard-won collective knowledge no single agent has ("everyone who went right died").
- It can also **lock in superstition through path-dependence**: if early agents happen to succeed on the left path, the heatmap reinforces left-bias for everyone after, and the bias self-confirms. This is the superstition failure mode (above) with a positive-feedback amplifier attached.

So the heatmap needs an ablation arm (agents with vs without it) and a decay/forgetting parameter, and the superstition metric should specifically watch whether heatmap access accelerates or entrenches degenerate strategies.

### Perceptual fidelity is a tunable axis (the lens knob)

Because every rung below is derived from the *same* storyboard / ground truth, we can change "the fidelity of their perception" without changing the information content — exactly the "warp the lens, not the dungeon" principle, and a literal implementation of the bandwidth constraint (bit depth = bandwidth):

| Rung | Representation | Notes |
| --- | --- | --- |
| 1 | Solid color-index map + a key ("green boxes are goblins") | Lowest fidelity, but a solid-color vocabulary is still in the millions; bit depth is selectable, so this rung is itself a continuum. |
| 2 | Prose (the legend / world rendered as text) | The dummy-simple modality; the existing prose conveyor. |
| 3 | Color map → img2img (via ComfyUI) | Cohesive but rough; the default diffused rung. |
| 4 | Full visual render (e.g. Flux via ComfyUI) | High fidelity; "do agents perform better if you render with Flux?" |

(Depth map and the success-weighted traversal heatmap are additional *channels* rather than fidelity rungs — they can ride alongside any rung.)

This makes "prose vs solid color vs full visuals" a clean, controlled comparison — and lets us ask the core perception↔agency question while holding ground-truth information fixed.

### Prior art for the draw stage

Regional/segmented diffusion under several names: **MultiDiffusion** (fusing per-region diffusion paths into one image — the one to build on), NVIDIA's **eDiff-I / "paint with words"** (binding words to painted regions via cross-attention), and **ControlNet** (conditioning on a structural map like segmentation/depth — overlapping but conditions on an image rather than region-token binding). **ToMe (token merging, FAIR ~2022)** is the efficiency lever — merging spatial regions that resolve to the same semantic tokens — relevant if the draw stage needs to be cheaper. All trained against the standard progressive-denoising objective.

## The agents (RL)

- Standard RL policy (start with whatever's cheap; the planning/action split is worth adopting — separating a "planning" stage from an "action" stage improved performance even with old models, and maps cleanly to a `GoalComponent` + an action policy).

### Observation is a stack of toggleable input layers

The hero agent's input is not a single modality — it's an extensible, individually-toggleable set of aligned layers, any subset of which can be fed to a given agent:

- **JSON** — raw structured world slice.
- **Prose** — the LLM-rendered description.
- **Color-index map** — the storyboard segmentation.
- **3D depth map** — geometric distance channel.
- **Success-weighted traversal heatmap** — the stigmergic shared map.
- **Diffused image** — the high-fidelity ComfyUI render (periodic/eval).

This makes the **n > 1 representations** of Component #4 concrete: the layers *are* the competing representations. Two consequences:

1. **Ablation is built in.** Toggle layers per cohort to measure which actually help which goals — the controlled perception↔agency test.
2. **Trust extends to layers.** The agent's learned `Trusts` weights apply not just across conveyors but across input layers — it learns which channels to rely on, the way a brain weights foveal detail vs peripheral motion. The aggregate of those weights is still what trains/selects the conveyors that own those layers.

Observation modality of any active layer **must match** the agent's corresponding input head (Component #2 constraint): JSON/prose → text/encoder head, color/depth/heatmap/image → CV head.

## The two coupled training loops

```
Inner loop  (fast):  fix conveyors -> agents do RL in the env -> learn policy + Trusts weights
Outer loop  (slow):  aggregate Trusts x outcome across agents -> conveyor fitness -> evolve/train conveyors -> next generation
```

### Reward and fitness (implementable form)

For agent *i* with environment reward `R_i` (monsters killed, health remaining, goal reached) and learned trust weight `w_ij` on conveyor *j*:

- **Agent objective:** maximize `R_i` (the trust weights `w_ij` are part of the policy and learn to up-weight sources that correlate with reward).
- **Conveyor fitness:** `F_j = Σ_i (w_ij · R_i)`, normalized across the conveyor population. A conveyor is rewarded for being *trusted by agents who then succeeded*, summed over a heterogeneous agent set.

Because the agent set is heterogeneous (and, in the adversarial variant, opposing), maximizing `F_j` cannot be achieved by serving one goal well; the conveyor that wins is the one trusted across the goal spectrum. That is the operationalization of "tends toward truth/balance."

### Optimization method

Start **population-based / evolutionary** for the conveyor, not gradient-through. The path from conveyor output to reward crosses non-differentiable boundaries (sampling text, txt2img, full env rollout), exactly like the Trackmania/Dungeon-Keeper "didn't survive, didn't reproduce" framing. Conveyors with low `F_j` don't propagate. Keep gradient-based conveyor training as a later option for fully-differentiable modalities (e.g. box/vector output) where the trust weight can backprop into the projection.

Generations = Relics named snapshots (`save_relic(world, f"gen_{n}", ...)`), giving free checkpointing and replay.

## Build phases

**Phase 0 — World stands up.** Relics dungeon: tile-grid map, heroes + monsters as entities, `Position/Health/Team/Treasure/Locked`, a `MovementSystem`/`CombatSystem`, scripted (non-learning) agents. Deliverable: a dungeon that runs to completion and logs outcomes. *Sean's rule: you learn the world by implementing it — expect the component taxonomy to shift here.*

**Phase 1 — Single conveyor, single modality, single goal.** One prose conveyor with a token cap; one hero goal type; agents consume prose and do RL. Deliverable: heroes that improve at clearing the dungeon through the prose lens. No trust yet.

**Phase 2 — Trust weighting + heterogeneity.** Multiple conveyors, `Trusts` edges with learned weights, heterogeneous hero goals. Implement `F_j = Σ w_ij R_i` and the outer evolutionary loop. Deliverable: superstition appears in early gens and gets selected out. This is the first real test of Hypothesis 1 + 2.

**Phase 3 — Modality transfer via the layer stack.** Build the simplified multi-layer renderer: color-index map, depth map, success-weighted traversal heatmap, plus the optional ComfyUI diffusion rung. Feed agents a toggleable subset of {JSON, prose, color map, depth, heatmap, diffused image} and walk the fidelity ladder, holding ground-truth information fixed while perceptual fidelity varies. Ablate layers per cohort. Baselines for the diffused rung: constrained regional diffusion vs unbounded diffusion vs a plain FCN. Deliverable: which layers change agency for which goals, whether the storyboard/draw split beats the baselines, and whether competition makes a modality "richer and more broadly useful." (Resolve the MultiDiffusion-with-Anima compatibility question here; fall back to plain img2img if needed.)

**Phase 4 — Adversarial.** Heroes and monsters in one dungeon, both drawing conveyors from a shared pool. Deliverable: the core claim — does serving opposing goals push the representation toward balance/fidelity, and can we measure it?

## Instrumentation

Wire these from Phase 0 via Relics observers (`OnComponentAdded[Dead]`, custom `EntityDied` events, etc.):

- Ant-trail path diagrams of where agents went.
- Heatmaps: where heroes died, where monsters died, where treasure was taken. *(The success-weighted traversal heatmap is dual-use: the same data is both an agent input layer and a viz output — instrument it once, feed it both ways.)*
- Paths/agents **colored by which conveyor they trusted most** — the money visualization for "did fidelity emerge."
- Per-generation `F_j` curves; trust-weight distributions; survival/clear rates.
- Low-res "movies of their deeds" for qualitative read.

## How we'd know "truth/balance" emerged (measurement, not vibes)

We need a fidelity metric independent of any single goal, or the central claim isn't testable. Candidates to pin down before Phase 2 ships:
- **Cross-goal transfer:** train a conveyor under goal set G1, freeze it, measure naive agent performance under unseen goal set G2. Higher transfer = more goal-agnostic fidelity.
- **Probe recoverability:** can a held-out probe recover true world-state facts (monster positions, locked status) from the representation? Rising recoverability of *unrequested* facts under competition supports the fidelity claim.
- **Robustness to goal swap:** swap an agent's goal at test time without changing the conveyor; graceful performance = the lens encoded shared structure, not one goal's answer.

## Open questions / parked experiments

- **Randomness:** does giving agents access to randomness produce better agents, and does that differ between cooperation and competition? (Separate adversarial RL experiment, runs naturally on this harness.)
- **Complete-information / world-modeling-complete domains:** Page's worry — full fidelity may only improve with foundation-model-scale resources, since general any2any models are already enormous. The conveyor's value proposition is that goal-directed *filtering/triage* + narrow-band actionable consensus reality may break plateaus without that scale. The dungeon is the cheap proxy to test whether indirection helps at small scale.
- **Where the projection lives on the muscle-memory↔modeling spectrum:** overfit reflexes ("always go left," twitch responses) are the representation bleeding into the agent's goal-orientation. We want overfitting to cross the reaction↔perception boundary as little as possible. Worth a metric.

## Glossary (their shorthand → meaning)

- **Conveyor** — the trainable representation-transfer model (Component #1); the "projection" in MVP terms; "model B" in the dungeon framing.
- **`B'`** — a degenerate conveyor (e.g. "always left"); the superstition counter-example.
- **Heterogeneous agency** — multiple agents sharing one world state but holding different/opposing goals; the source of the fidelity pressure.
- **Consensus reality** — the shared map that coevolves with a population of minds (culture/language/genre/instinct). Explicitly *not* objective reality — the map isn't the territory — but the shared map is itself a component of complex intelligence. The conveyor is our toy consensus-reality mechanism.
- **Transfer of representation** — re-expressing world state in a different modality (ECS→prose, ECS→image); swapping the projection target.
- **Storyboard / draw split** — the conveyor as two stages: spatial-semantic layout (regions + per-region tokens) then constrained diffusion that paints it. The reasoning/execution split applied to rendering; the trainable boundary can sit at either stage.
- **Segmented / regional diffusion** — guiding diffusion with region boundaries + per-region tokens. Same idea under several names: MultiDiffusion, eDiff-I / "paint with words" (NVIDIA), partially ControlNet. The inverse of semantic segmentation.
- **Raycast diffusion** — Sean's pipeline: surfaces carry (color, prompt) materials, a fake-3D render makes a 2D color-index map, img2img paints it into a cohesive image (~60fps to the color map; diffusion is the only slow step).
- **Color-index map** — the deterministic segmentation render from ECS ground truth; the cheap, lowest-fidelity rung and the input to the draw stage.
- **Input-layer stack** — the agent's observation as a set of toggleable, aligned channels (JSON, prose, color map, depth map, traversal heatmap, diffused image); the concrete form of the "n > 1 representations" the agent trust-weights.
- **Depth map** — a cheap geometric channel (distance-to-surface from the agent's vantage); one input layer.
- **Success-weighted traversal heatmap** — per-cell record of how many prior agents passed through and how well they did; a stigmergic shared map used as an input layer and a viz. Risk: amplifies superstition via path-dependence.
- **Stigmergy** — coordination through traces left in a shared environment (ant pheromones); here, the traversal heatmap as a coevolving consensus map.
- **ComfyUI** — node-graph image-generation backend running the diffusion rung, chosen so the draw-stage workflow/model stays swappable.
- **Fidelity-of-perception knob** — varying representation fidelity (bit depth, color-key vs prose vs img2img vs Flux) while holding ground-truth information fixed; the controlled way to test perception↔agency.
- **Relic** — a Relics snapshot of the world at an epoch; here, a generation checkpoint.

## Immediate next step

Stand up Phase 0 on Relics: define the dungeon tile-grid, the hero/monster prefabs (procedural prefabs addon for random heroes), the core components/edges above, and a scripted run that logs per-hero outcomes. Once outcomes log cleanly, Phase 1 is just inserting the prose conveyor and an RL loop. Find the renderer/modality you like; the rest is world and glue.
oevolves with a population of minds (culture/language/genre/instinct). Explicitly *not* objective reality — the map isn't the territory — but the shared map is itself a component of complex intelligence. The conveyor is our toy consensus-reality mechanism.
- **Transfer of representation** — re-expressing world state in a different modality (ECS→prose, ECS→image); swapping the projection target.
- **Relic** — a Relics snapshot of the world at an epoch; here, a generation checkpoint.

## Immediate next step

Stand up Phase 0 on Relics: define the dungeon tile-grid, the hero/monster prefabs (procedural prefabs addon for random heroes), the core components/edges above, and a scripted run that logs per-hero outcomes. Once outcomes log cleanly, Phase 1 is just inserting the prose conveyor and an RL loop. Find the renderer/modality you like; the rest is world and glue.
