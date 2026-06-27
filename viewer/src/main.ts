import { DungeonScene, type ViewMode } from "./scene";
import { defaultTextures, tilesetTextures } from "./textures";
import type { EvolutionFrame, HeatmapFrame, InitFrame, StateFrame, TrustFrame } from "./types";
import { connectBridge } from "./ws";

const BRIDGE_URL = "ws://localhost:8765";

const app = document.getElementById("app")!;
const statusEl = document.getElementById("status")!;
const tickEl = document.getElementById("tick")!;
const modeButton = document.getElementById("mode") as HTMLButtonElement;
const cameraButton = document.getElementById("camera") as HTMLButtonElement;
const heatmapButton = document.getElementById("heatmap") as HTMLButtonElement;
const tilesetInput = document.getElementById("tileset") as HTMLInputElement;
const tilePxInput = document.getElementById("tilepx") as HTMLInputElement;
const floorIdxInput = document.getElementById("flooridx") as HTMLInputElement;
const wallIdxInput = document.getElementById("wallidx") as HTMLInputElement;

const scene = new DungeonScene(app);

let mode: ViewMode = "3d";
function setViewMode(nextMode: ViewMode): void {
  mode = nextMode;
  scene.setMode(mode);
  modeButton.textContent = mode === "3d" ? "Switch to 2D" : "Switch to 3D";
  cameraButton.disabled = mode !== "3d";
}

modeButton.addEventListener("click", () => {
  setViewMode(mode === "3d" ? "2d" : "3d");
});

let cameraManual = false;
cameraButton.addEventListener("click", () => {
  cameraManual = !cameraManual;
  scene.setCameraControlEnabled(cameraManual);
  cameraButton.textContent = cameraManual ? "Camera: manual" : "Camera: auto";
});

let heatmapOn = true;
heatmapButton.addEventListener("click", () => {
  heatmapOn = !heatmapOn;
  scene.setHeatmapVisible(heatmapOn);
  heatmapButton.textContent = heatmapOn ? "Heatmap: on" : "Heatmap: off";
});

// --- tileset picker ---------------------------------------------------------
let tilesetImage: HTMLImageElement | null = null;

function applyTileset(): void {
  if (!tilesetImage) {
    scene.setTextures(defaultTextures());
    return;
  }
  scene.setTextures(
    tilesetTextures(tilesetImage, {
      tilePx: Number(tilePxInput.value) || 0,
      floorIndex: Number(floorIdxInput.value) || 0,
      wallIndex: Number(wallIdxInput.value) || 0,
    }),
  );
}

tilesetInput.addEventListener("change", () => {
  const file = tilesetInput.files?.[0];
  if (!file) return;
  const img = new Image();
  img.onload = () => {
    tilesetImage = img;
    applyTileset();
  };
  img.src = URL.createObjectURL(file);
});

for (const input of [tilePxInput, floorIdxInput, wallIdxInput]) {
  input.addEventListener("change", applyTileset);
}

// --- bridge -----------------------------------------------------------------
function loadInit(frame: InitFrame): void {
  scene.init(frame);
  applyTileset(); // re-apply textures with the now-known map dimensions
}

function loadState(frame: StateFrame): void {
  scene.update(frame);
  tickEl.textContent = `tick ${frame.tick}`;
}

function loadHeatmap(frame: HeatmapFrame): void {
  scene.loadHeatmap(frame);
}

const trustEl = document.getElementById("trust")!;
const trustRowsEl = document.getElementById("trust-rows")!;
const evolutionEl = document.getElementById("evolution")!;
const evolutionMetaEl = document.getElementById("evolution-meta")!;
const evolutionReturnsEl = document.getElementById("evolution-returns")!;
const evolutionFitnessEl = document.getElementById("evolution-fitness")!;

function loadTrust(frame: TrustFrame): void {
  const heading = trustEl.querySelector("h4")!;
  heading.textContent = `Lens trust — ${frame.goal}`;
  trustRowsEl.replaceChildren(
    ...frame.channels.map((ch) => {
      const row = document.createElement("div");
      row.className = "row";
      row.innerHTML =
        `<span class="name">${ch.label}</span>` +
        `<span class="bar"><span class="fill" style="width:${Math.round(ch.weight * 100)}%"></span></span>` +
        `<span class="pct">${Math.round(ch.weight * 100)}%</span>`;
      return row;
    }),
  );
  trustEl.style.display = "block";
}

function loadEvolution(frame: EvolutionFrame): void {
  const generation = frame.generation + 1;
  evolutionMetaEl.textContent =
    `gen ${generation}/${frame.generations} · ${frame.phase}` +
    (frame.best ? ` · best ${frame.best.id.slice(0, 8)} (${frame.best.score.toFixed(2)})` : "") +
    ` · transfer ${frame.transfer.toFixed(2)}`;

  evolutionReturnsEl.replaceChildren(
    ...Object.entries(frame.returns).map(([goal, score]) => {
      const row = document.createElement("span");
      row.className = "pill";
      row.textContent = `${goal} ${score.toFixed(2)}`;
      return row;
    }),
  );

  const peak = Math.max(1, ...frame.fitness.map((row) => Math.abs(row.score)));
  evolutionFitnessEl.replaceChildren(
    ...frame.fitness.map((fit) => {
      const row = document.createElement("div");
      row.className = fit.score < 0 ? "row negative" : "row";

      const name = document.createElement("span");
      name.className = "name";
      name.textContent = `#${fit.rank} ${fit.id.slice(0, 8)}`;

      const bar = document.createElement("span");
      bar.className = "bar";
      const fill = document.createElement("span");
      fill.className = "fill";
      fill.style.width = `${Math.round((Math.abs(fit.score) / peak) * 100)}%`;
      bar.append(fill);

      const score = document.createElement("span");
      score.className = "pct";
      score.textContent = fit.score.toFixed(2);

      row.append(name, bar, score);
      return row;
    }),
  );
  evolutionEl.style.display = "block";
}

connectBridge(BRIDGE_URL, {
  onInit: loadInit,
  onState: loadState,
  onHeatmap: loadHeatmap,
  onTrust: loadTrust,
  onEvolution: loadEvolution,
  onStatus: (live) => {
    statusEl.textContent = live ? "live" : "disconnected";
    statusEl.className = live ? "live" : "down";
  },
});

// --- programmatic control (used by the Playwright screenshot harness) --------
declare global {
  interface Window {
    __viewer: {
      ready: boolean;
      loadInit: (frame: InitFrame) => void;
      loadState: (frame: StateFrame) => void;
      loadHeatmap: (frame: HeatmapFrame) => void;
      loadTrust: (frame: TrustFrame) => void;
      loadEvolution: (frame: EvolutionFrame) => void;
      setHeatmapVisible: (visible: boolean) => void;
      setCameraControlEnabled: (enabled: boolean) => void;
      setMode: (mode: ViewMode) => void;
      setCameraTile: (mode: ViewMode, x: number, y: number, rotationDeg: number, zoom?: number) => void;
      setCameraVectors: (position: [number, number, number], target: [number, number, number]) => void;
      clearCamera: () => void;
    };
  }
}

window.__viewer = {
  ready: true,
  loadInit,
  loadState,
  loadHeatmap,
  loadTrust,
  loadEvolution,
  setHeatmapVisible: (visible) => scene.setHeatmapVisible(visible),
  setCameraControlEnabled: (enabled) => {
    cameraManual = enabled;
    scene.setCameraControlEnabled(enabled);
    cameraButton.textContent = enabled ? "Camera: manual" : "Camera: auto";
  },
  setMode: setViewMode,
  setCameraTile: (mode, x, y, rotationDeg, zoom) => scene.setCameraTile(mode, x, y, rotationDeg, zoom),
  setCameraVectors: (position, target) => scene.setCameraVectors(position, target),
  clearCamera: () => {
    cameraManual = false;
    cameraButton.textContent = "Camera: auto";
    scene.clearCamera();
  },
};
