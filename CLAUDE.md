# CLAUDE.md

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.

---

# Project: Conveyor Dungeon

A multi-agent ECS testbed for goal-driven representation transfer. The design spec is
[`dungeon.md`](dungeon.md) — read it before touching the architecture. The repo currently
implements **Phase 0** ("the world stands up"): a fixed tile-grid dungeon where scripted
heroes/monsters move, fight, loot, and die on the **Relics** ECS, with outcome logging,
generation snapshots, and a Three.js viewer. See [`README.md`](README.md) for run commands.

## Stack & conventions

- **Python 3.12+, async-first.** Use modern types (`X | None`, `list[...]`, `dict[...]`) —
  never `typing.Optional`/`List`. The sim loop, websocket bridge, and LLM adapters are async.
- **uv** for everything: `uv run pytest`, `uv run ruff check src tests`, `uv run pyright src tests`,
  `uv run dungeon`. The full bar (ruff + pyright + pytest) must stay green.
- **ECS = Relics.** Components and edges are `@pydantic.dataclasses.dataclass(frozen=True)`
  subclasses of `relics.Component` / `relics.Edge`. New shared trait → its own component
  ("build the legos"). Systems subclass `relics.System`, define `query()`/`process()`, and
  order via `deps()` (`{RunOrder.AFTER: [...]}`).
- **Mutating a (frozen) component:** `replace_component(entity, dataclasses.replace(old, ...))`
  from `dungeon/util.py`. There is no in-place mutate.
- **Viewer** is Vite + TypeScript + Three.js in `viewer/`. Keep `npm run build` (tsc + vite)
  clean. Entity rendering is driven by the `Shape` component; the bridge wire format
  (`bridge/schema.py`) stays minimal and viewer-agnostic.
- **Tests verify behavior**, per "Goal-Driven Execution": new systems/bridge fields/map logic
  get a pytest. Drive a single system in isolation via `tests/conftest.py:run_system`.

## Gotchas (already cost us once — don't rediscover)

- The **published Relics (v0.2.0)** has only **sync `World.tick()`** — no `async_tick`/
  `AsyncSystem`. The async loop wraps the sync tick. `tick()` drains the observer queue.
- **tcod** pathfinding (`Grid.next_step`) raises "cyclic loop" on degenerate 1-row grids;
  it's caught and returns `None`. Real maps (height 24) are fine. Cost arrays are indexed `[y, x]`.
- **Viewer fog** must be off for the 2D top-down camera (it sits ~100u up, beyond fog far →
  black frame). 3D keeps fog for the Windows-Maze look.
- OpenRouter `message.content` can be `str | list | None` — handle all three.
- Entity "kind" maps explicitly (`{"heroes": "hero", ...}`); never `team_id.rstrip("s")`
  (that yields `"heroe"`).

## Scope discipline

This is a phased research project — **do not build ahead of the current phase.** RL agents,
`Trusts`-weighted conveyor fitness, the prose conveyor wired into the loop, the image-layer
stack/ComfyUI, and the adversarial variant are later phases. The `conveyor/` package is
Phase-1 scaffolding (adapters + `ProseConveyor`), intentionally not wired into the sim loop.
When a task would cross into a later phase, confirm before expanding scope.
