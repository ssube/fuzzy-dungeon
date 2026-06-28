# Fuzzy Dungeon

A multi-agent ECS testbed for **goal-driven representation transfer** (see
[`dungeon.md`](dungeon.md) for the full design). This repo implements **Phase 0** —
"the world stands up": a fixed tile-grid dungeon where scripted heroes and monsters
move, fight, loot, and die on the [Relics](https://github.com/ssube/relics) ECS, with
per-hero outcome logging, generation snapshots, and a live browser viewer.

## Architecture

```
ECS world (Relics)  ──>  websocket bridge (JSON)  ──>  Three.js viewer (2D + 3D)
   │                                                     ▲
   ├─ components: Position, Health, Team, Attack, Treasure, Locked, Shape, Intent, Dead
   ├─ systems:    ScriptedAI → Movement → Combat   (sync, ordered by deps)
   ├─ pathfinding: tcod (C-accelerated A*) on a numpy cost grid
   ├─ observers:  Dead → record death + remove corpse
   └─ outcomes:   per-hero kills / treasure / hp / survival → outcomes.json
```

The simulation loop is **async** (the websocket bridge, tick pacing, and LLM adapters
share one event loop); the ECS `world.tick()` is a synchronous CPU step within it.

## Setup

```bash
uv sync --extra dev          # Python deps (provisions Python 3.12, Relics from git)
cd viewer && npm install     # viewer deps
```

## Run

```bash
# 1. Generate the fixed dungeon (committed to maps/dungeon.json; deterministic per seed)
uv run python -m dungeon.generate_map --seed 1337

# 2a. Headless run — plays to completion, writes outcomes.json + relics/gen_0.json
uv run dungeon --no-viewer

# 2b. With the live viewer — waits for a browser, then streams the run
uv run dungeon                       # bridge on ws://localhost:8765
cd viewer && npm run dev             # open the printed URL; toggle 2D / 3D
```

`uv run dungeon` is the **scripted Phase-0 sim** (hardcoded AI, no learning) — its
`relics/gen_0.json` snapshot has no conveyors or genes by design. The run ends when a side is
wiped out *or* all treasure has been looted.

To watch a **trained, genetically-evolved hero** instead — one that acts on a learned softmax
*trust* over its lens stack — use watch mode. It trains one cohort up front (the warmup), then
streams that hero to the same viewer, **looping episodes continuously**; the HUD shows its
per-channel trust and the traversal heatmap overlay:

```bash
uv run dungeon-watch --goal looter --layers text,indexed,purpose,depth,heatmap    # bridge on :8765
cd viewer && npm run dev                                                   # open the URL
```

Learned heroes default to the original compact `mlp` policy. Use `--policy-net` (or its alias
`--network`) with `train` or `evolve` to select `mlp`, `deep`, or `residual`; `evolve --model`
still refers only to the prose LLM backend.

The **3D view** is a first-person walk through extruded, brick-textured corridors
(Windows-3D-Maze style); the **2D view** is a top-down overview. Entities are drawn by
their `Shape` component (hero = cube, monster = sphere, treasure = tube). You can pick a
**tileset image** in the HUD to texture the floor and walls in both views.

## Screenshots (Playwright harness)

Deterministically render the maze from a chosen tile and rotation — works headless via
SwiftShader, no GPU required:

```bash
cd viewer && npm run build           # build once
uv run playwright install chromium   # one-time browser install
uv run python -m dungeon.screenshot --mode 3d --tile 12 8 --rotation 90 --out maze.png
uv run python -m dungeon.screenshot --mode 2d --tile 20 12 --zoom 14 --out top.png
```

## Test & checks

```bash
uv run pytest          # ECS systems, map, bridge, conveyor, screenshot harness
uv run ruff check src tests
uv run pyright src tests
```

## Layout

- `src/dungeon/` — components, edges, systems, grid/pathfinding, map gen+loader,
  observers, outcomes, async sim loop, websocket bridge, conveyor (prose) scaffolding.
- `viewer/` — Vite + TypeScript + Three.js front-end.
- `maps/dungeon.json` — the committed fixed map (regenerate per run/stage).

## Not yet built (later phases)

RL agents, trust-weighted conveyor fitness, the prose conveyor wired into the loop, the
image-layer stack (color-index/indexed/purpose/depth/heatmap, ComfyUI diffusion), and the adversarial
hero-vs-monster variant. The `conveyor/` package ships the prose interface plus Ollama
and OpenRouter adapters as scaffolding for Phase 1.
