# Fuzzy Dungeon — Developer & Architecture Guide

This guide is the map of the codebase: how the pieces fit, where the genetics live, and the exact
seams to extend. For the *why*, see [`whitepaper.md`](whitepaper.md); for the original design intent
and phase plan, see [`dungeon.md`](../dungeon.md). For run commands and the green-bar, see
[`README.md`](../README.md) and [`CLAUDE.md`](../CLAUDE.md).

## 1. Mental model in one paragraph

A fixed tile **world** is an ECS (Relics). Heroes are RL agents; they never see the world directly —
they see a **stack of channels**, each produced by a **conveyor** (a "lens"). Every lens is an ECS
*entity* carrying a **gene** that encodes its bandwidth/fidelity. The agent learns a **trust**
softmax over the channels and an action policy (inner loop, REINFORCE). A conveyor's fitness is the
trust-weighted return it earned across agents with different goals, `F_j = Σ_i w_ij·R_i`, read
straight off the `Trusts` graph edges; the outer loop selects and mutates genes by that fitness. A
**generation** is a `save_relic` snapshot of the whole graph.

## 2. Package map

```
src/dungeon/
  components.py        # all ECS components (Position, Health, … ConveyorGene, LensGene,
                       #   MemoryGene, TraversalMap, Goal, CohortReturn, Intent, markers)
  edges.py             # Wants, Trusts (the want/trust graph)
  worldmap.py          # DungeonMap, load_map_file, build_grid, populate_world
  grid.py              # static wall grid + tcod pathfinding
  prefabs.py           # entity prefabs (hero/monster/treasure/door)
  systems/             # the sim pipeline
    ai.py              #   ScriptedAISystem  (writes Intent; the non-learning controller)
    movement.py        #   MovementSystem    (applies Intent; deterministic collision order)
    combat.py          #   CombatSystem      (order-free: snapshot then apply)
  observers.py         # DeathObserver (OnComponentAdded[Dead]) → OutcomeLog, removes corpse
  outcomes.py          # per-hero kill/treasure ledgers (the R_i building blocks)
  sim.py, cli.py       # the async sim loop + `dungeon` CLI
  spatial.py           # maintained Position QuadTree (nearby())
  bridge/schema.py     # viewer wire format (init/state/heatmap frames)
  screenshot.py        # Playwright screenshot harness (window.__viewer)

  conveyor/            # the lenses (the representation layer)
    base.py            #   Conveyor protocol, ProseConveyor, Representation type
    template.py        #   TemplateProseConveyor + bucketing/bearing helpers (Phase 1)
    genome.py          #   genes + gather/render + ALL gene factories & mutations
    lens.py            #   Lens protocol + TextLens / VisionLens / MemoryLens
    llm/               #   pluggable async LLM backends
      base.py          #     LLMAdapter protocol
      ollama_adapter.py, openrouter_adapter.py   # real backends
      fake.py          #     FakeAdapter (deterministic, hermetic)
      cache.py         #     CachingAdapter (content-addressed; persists for replay)

  render/              # ECS ground truth → image channels (numpy, egocentric)
    palette.py         #   kind/terrain → integer class + RGB (mirrors viewer KIND_COLOR)
    layers.py          #   color_index_map + egocentric_crop
    depth.py           #   wall_distance_field (cached BFS) + depth_crop
    heatmap.py         #   TraversalMap helpers: blank/accumulate/decay/degrade/heatmap_crop
    shaders.py         #   Shader protocol, ShaderChain, GaussianBlur/Mask/BitDepth/Identity
    diffuse.py         #   ComfyUIClient + DiffusedLayer (STUB; the Comfy seam)

  rl/                  # the agents
    encode.py          #   encode_prose: hashed uni/bi-gram text head
    heads.py           #   ImageHead: per-modality CNN → [dim]
    trust_policy.py    #   TrustPolicyNet (Phase 2) + MultiModalTrustPolicy (Phase 3)
    env.py             #   build_arena, DungeonEnv (Phase 1), ArenaHandle, query helpers
    reinforce.py       #   Phase-1 single-conveyor trainer
    cli.py             #   `dungeon-train`

  evolve/              # the two coupled loops
    goals.py           #   Goal kinds + default_goals + satisfaction predicates
    channels.py        #   Observation, StackSpec, stack_spec, build_features
    env.py             #   TrustArena (async, lens-stack obs, goal-conditioned reward)
    inner.py           #   train_cohort (REINFORCE + trust), rollout
    population.py       #   Population: seed/lenses/record_cohort/fitness/select_and_mutate/snapshot
    metrics.py         #   evaluate_policy, cross_goal_transfer, ablation_sweep
    outer.py           #   evolve(): the generation loop
    record.py          #   replay (recreate) + ObservationRecorder (save-as-we-go)
    cli.py             #   `dungeon-evolve`

viewer/                # Vite + TS + Three.js (2D top-down / 3D first-person)
  src/scene.ts         #   DungeonScene incl. loadHeatmap/setHeatmapVisible overlay
  src/main.ts          #   wiring + window.__viewer API + HUD toggles
tests/                 # pytest: one per system/mechanism; screenshot tests Playwright-gated
```

## 3. ECS conventions (read before touching the world)

- Components/edges are `@pydantic.dataclasses.dataclass(frozen=True)` subclasses of
  `relics.Component` / `relics.Edge`. They are **pure data**.
- **Mutating a frozen component** = replace it: `replace_component(entity, dataclasses.replace(old,
  …))` from `dungeon/util.py` (there is no in-place mutate; this also fires the add/remove observer
  hooks the bridge uses).
- **Kind is decided by markers, not strings.** `Hero`/`Monster`/`Treasure`/`Door` are marker
  components; "is this a hero?" is `entity.has_component(Hero)`, and "all heroes" is the indexed
  query `world.query().with_all([Hero])`. Do **not** parse `Team.team_id`.
- A new shared trait gets **its own component** ("build the legos"). `Door` and `Locked` are
  separate because a door can be unlocked and a chest can be locked.
- Systems subclass `relics.System`, define `query()` and `process(entities, components, delta)`,
  and order via `deps()` (`{RunOrder.AFTER: [...]}`).
- **Determinism rule (load-bearing):** `query().execute_entities()` yields entities in *set order*
  (hash-based) and entity ids are wall-clock-seeded, so any order-sensitive system must sort by a
  stable semantic key (e.g. `Position`), or the trajectory/RL-signal/replay diverge across processes.
  `MovementSystem` sorts collision resolution by position; `CombatSystem` is order-free by design.

## 4. The conveyor / lens system

Everything an agent perceives is a **channel** produced by a **lens** (`conveyor/lens.py`). A lens
satisfies a tiny protocol:

```python
class Lens(Protocol):
    name: str          # the channel key == the conveyor entity id (str)
    kind: str          # "text" | "image"
    modality: str      # text|json|prose|colormap|indexed|purpose|depth|heatmap
    out_channels: int  # CNN in-channels for image lenses (0 for text)
    async def produce(self, world, dungeon, hero_id) -> str | np.ndarray: ...
```

Three implementations:

- **`TextLens`** — gathers one emphasis-prioritized slice from a `ConveyorGene` (`genome.gather`)
  and renders it to the gene's `modality`: `text` (keyword word-list, `as_text`), `json`
  (`as_json`), or `prose` (await `adapter.complete(...)` — a language model over the same slice).
  Prose is the only async/expensive path; it is memoized by `CachingAdapter`.
- **`VisionLens`** — renders `colormap` (`render/layers.color_index_map`), `indexed`
  (`render/layers.indexed_map`), `purpose` (`render/layers.purpose_map`), or `depth`
  (`render/depth.depth_crop`) as an egocentric `K×K` crop. The categorical `indexed` layer stays
  integer-valued, `purpose` is a binary semantic mask (`blocking`, `interactive`, `danger`,
  `loot`), and the other vision layers apply the `LensGene`'s shader chain
  (`render/shaders.chain_from_gene`). Output is channel-last `[K, K, C]`.
- **`MemoryLens`** — crops the shared `TraversalMap` egocentrically and degrades it by the
  `MemoryGene` (`render/heatmap.heatmap_crop` with blur/noise). Output `[K, K, 1]`.

A **stack** is just a list of lenses. `evolve/channels.py` turns the stack into the policy's shape:
`stack_spec(lenses)` returns the canonical channel order (text first, then image) as a `StackSpec`
(`text_names`, `image_specs: name→in_channels`); `build_features(obs, spec, dim)` encodes an
`Observation` into `([n_text, dim] text features, {name: [C,H,W]} image tensors)`. Text channels go
through the fixed hashed `encode_prose`; image channels are handed raw to the policy's CNN heads.

The default policy (`rl/trust_policy.MultiModalTrustPolicy`, selected as `--policy-net mlp`) holds
`trust_logits[n_channels]`, a `ImageHead` per image modality, and an MLP. `forward(text_feats,
image_layers)` runs the heads, stacks all channel features in canonical order, takes the **convex
combination** under `softmax(trust_logits)`, and maps to action logits. `.trust_weights` (length
`n_channels`) is what gets written onto the `Trusts` edges. `--policy-net deep` and
`--policy-net residual` swap in larger action heads; the residual multimodal variant also mixes
channel features before the same static trust weighting. (The Phase-2 `TrustPolicyNet` is the
text-only special case, kept for back-compat.)

## 5. Genetics (genes, mutation, selection)

All genes are frozen components; all factories and mutations live in `conveyor/genome.py`.

| Gene | Fields (the bandwidth/fidelity) | `random_*` | `mutate_*` |
| --- | --- | --- | --- |
| `ConveyorGene` (text) | `emphasis=(monster,treasure,hero)`, `radius`, `max_entities`, `modality` | `random_gene(rng, modality)` | `mutate_gene` (gaussian emphasis, ±1 caps; modality preserved) |
| `LensGene` (vision) | `modality` (colormap/indexed/purpose/depth), `blur`, `mask`, `bit_depth`, `crop` | `random_lens_gene(rng, modality)` | `mutate_lens_gene` (gaussian blur/mask, step bit-depth/crop; indexed/purpose preserve their configured crops) |
| `MemoryGene` (memory) | `decay`, `blur`, `noise`, `crop` | `random_memory_gene(rng)` | `mutate_memory_gene` |

Legal ranges are module constants (`RADIUS_RANGE`, `EMPHASIS_RANGE`, `BLUR_RANGE`, `MASK_RANGE`,
`BIT_DEPTH_CHOICES`, `CROP_CHOICES`, `DECAY_RANGE`, …); every mutation clamps. Memory decay is kept
in a slow 0-10% per-generation band so useful path history is not erased immediately. **Lens *type*
(`modality`) is structural and never mutates; only the allocation/fidelity does.**

The `Population` (`evolve/population.py`) owns three pools of conveyor entities (`text_ids`,
`vision_ids`, `memory_ids`) plus goal and delegate entities and the singleton that carries the
`TraversalMap`. Selection is **per-pool truncation** (`select_and_mutate` → `_evolve_pool`): within
each pool the top half by `F_j` survive and the bottom half are overwritten with mutated survivors.
A pool of size < 2 has no peer to select against and is left unchanged, so to actually evolve vision
lenses give them a pool (`--n-vision >= 2`).

## 6. The two loops

**Inner (`evolve/inner.py`).** `train_cohort(arena, …)` runs REINFORCE. Rollouts are async (the
`prose` lens awaits a model); `train_cohort` drives each episode with `asyncio.run(_run_episode(...))`,
encodes observations via `build_features`, samples actions from `MultiModalTrustPolicy`, and updates
with the advantage-normalized policy-gradient. It returns a `CohortResult`: the trained policy, the
mean held-out return `R_i`, and `trust: {channel_name → weight}` over the *whole* stack.

**Outer (`evolve/outer.py`).** `evolve(...)` per generation:
1. build the lens stack from the current genes (`pop.lenses(adapter)`);
2. for each goal, `train_cohort` → `pop.record_cohort(goal, R_i, trust)` (writes `Wants`→goal and
   `Trusts(weight)`→each conveyor entity, plus `CohortReturn` on the delegate);
3. deposit each cohort's return-weighted path into the shared `TraversalMap` (`pop.deposit`);
4. `F_j = pop.fitness()` read off the `Trusts` edges (over **all** lenses);
5. `cross_goal_transfer` for the falsifiability metric;
6. `pop.forget()` (decay the memory map by the memory gene);
7. `pop.snapshot("gen_n")` + write `gen_n.prose.json` (the LLM cache);
8. `pop.select_and_mutate(F_j)`.
After the loop, `ablation_sweep` reports return per channel subset.

Reward and goals (`evolve/env.py`, `evolve/goals.py`): each goal is a concrete predicate
(`kill≥k`/`loot≥m`/`survive≥T`) checked against the per-hero ledgers + alive state; the `TrustArena`
shapes reward toward the goal's objective with a terminal clear bonus, and tracks visited cells for
the heatmap deposit. Survivors are shaped away from monsters and can receive a terminal remaining-HP
bonus (`--survivor-flee-reward`, `--survivor-health-bonus`) so survival does not collapse into
slayer-like hallway rushing. Any learned hero can also be penalized for parking with
`--parking-penalty`, which starts after a same-cell streak reaches `--parking-turns`
stationary ticks.

## 7. Persistence & replay (recreate, don't store)

- A generation snapshot is `save_relic(world, "gen_n")`; reload with `load_generation` using
  `COMPONENT_REGISTRY` / `EDGE_REGISTRY` (in `population.py`) so the custom genes/edges/map
  reconstruct. **Register any new gene component there** or it won't round-trip.
- The record of "what an agent saw" is **relic + per-episode seed + prose cache** — nothing else,
  because every channel is a pure function of `(world-state, gene)`. `record.replay(dungeon, dir,
  "gen_n", goal, seed=…)` rebuilds the lenses (`lenses_from_world`) and re-renders an episode's
  channels deterministically (prose served from the persisted cache, or `FakeAdapter`).
- The **determinism contract** is the pure-render property (same world-state + gene ⇒ identical
  channel), validated in `tests/test_record.py`. `ObservationRecorder` is the optional disk-heavy
  "save-as-we-go" path (`--record`), never the source of truth.

## 8. Extension points (the seams)

**Add a new image channel / lens.** Write `render/<x>.py` producing an egocentric `[K,K,C]` numpy
crop from ground truth. Add a `Lens` implementation in `conveyor/lens.py` (set `kind="image"`,
`modality`, `out_channels`). If it should *evolve*, add a gene component (§ below) and a pool in
`Population.seed` + a branch in `select_and_mutate`. The CNN head and trust slot are automatic — the
policy is sized from `stack_spec`.

**Add a new gene / evolvable trait.** Add the frozen component in `components.py`; add
`random_*`/`mutate_*` in `conveyor/genome.py` with clamped ranges; register it in
`population.COMPONENT_REGISTRY`; seed it as a pool and mutate it in `select_and_mutate`.

**Add a new text modality.** It's a `modality` string on `ConveyorGene` + a branch in
`TextLens.produce` (and `genome.as_*` if it's a new rendering of the slice). It encodes through the
existing text head for free.

**Wire the ComfyUI diffusion rung.** `render/diffuse.py` defines the seam: `ComfyUIClient.build_workflow`
returns the node-graph for the `colormap` storyboard; flip `enabled=True` and implement `render` to
POST to a Comfy endpoint and return the image. Then add a `DiffusionLens` (image lens) that calls it
periodically/at eval (not per tick — it's the expensive draw stage). Diffusion **must** go through
Comfy; there is intentionally no alternate backend.

**Add a new goal kind.** Add the constant + predicate in `evolve/goals.py` (`satisfied`,
`progress`, `approaches_*`), extend `default_goals`, and add reward shaping in `TrustArena` if it
needs a new objective. Goals must stay concrete and query-answerable, not abstract reward knobs.

**Add a fidelity metric.** Put it in `evolve/metrics.py` (e.g. probe recoverability), call it from
`outer.evolve`, and surface it on `GenerationStats`. Keep it goal-agnostic.

**Swap the LLM backend.** Implement the `LLMAdapter` protocol (`complete(system, prompt, model,
max_tokens) -> str`) in `conveyor/llm/`; select it in `outer.make_adapter`. Wrap real backends in
`CachingAdapter`; use `FakeAdapter` for tests.

## 9. The viewer

Vite + TypeScript + Three.js. The bridge wire format (`bridge/schema.py`) is minimal and
viewer-agnostic: `init` (map), `state` (entities/deaths), and `heatmap`
(`build_heatmap_frame(TraversalMap)` → `{type, width, height, cells:[0..1]}`, with log-compressed
positive intensity so old trail cells remain visible beside hotspots). `scene.ts` renders
entities by their `Shape` component and draws the heatmap as a low-res translucent `DataTexture`
floor overlay (`loadHeatmap` / `setHeatmapVisible`), in the shared scene so both the 2D ortho and 3D
perspective cameras show it; the HUD has a `Heatmap: on/off` toggle. The Playwright harness
(`screenshot.py`) drives `window.__viewer` (`loadInit/loadState/loadHeatmap/setHeatmapVisible/
setCameraTile/…`) and serves `viewer/dist`; keep `npm run build` (tsc + vite) clean.

Gotcha: disable scene fog for the 2D top-down camera (it sits far above, beyond fog range, else the
frame is black); the `DataTexture` needs `flipY=true` + `NearestFilter` to align cell `(x,y)` with
world `(x, z=y)`.

## 10. Running it & the green bar

```
uv run dungeon                          # the sim + websocket bridge (viewer connects)
uv run dungeon-train                    # Phase-1 single-conveyor REINFORCE
uv run dungeon-evolve --generations 5 --pop 8 \
    --layers text,prose,colormap,indexed,purpose,depth,heatmap --llm-backend fake
                                        # the two coupled loops; one relic per generation

uv run pytest                           # behavior tests (Playwright screenshot tests auto-skip
                                        #   when the viewer isn't built / Chromium absent)
uv run ruff check src tests
uv run pyright src tests
(cd viewer && npm run build)            # tsc + vite, must stay clean
```

The full bar (ruff + pyright + pytest, and `npm run build` for viewer changes) must stay green.
New systems / bridge fields / map logic / lenses / genes get a pytest; drive a single system in
isolation via `tests/conftest.py:run_system`. Tests verify *behavior and mechanism*, never a
particular emergent outcome (no test asserts superstition).

## 11. Scope discipline

This is a phased research project; don't build ahead of the current phase. The diffusion rung
(ComfyUI), trainable storyboards, probe-recoverability, and the adversarial hero-vs-monster variant
(Phase 4) are later work. When a change would cross into a later phase, confirm before expanding
scope.
