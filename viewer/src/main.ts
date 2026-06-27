import { DungeonScene, type ViewMode } from "./scene";
import { defaultTextures, tilesetTextures } from "./textures";
import type { HeatmapFrame, InitFrame, StateFrame, TrustFrame } from "./types";
import { connectBridge } from "./ws";

const BRIDGE_URL = "ws://localhost:8765";

const app = document.getElementById("app")!;
const statusEl = document.getElementById("status")!;
const tickEl = document.getElementById("tick")!;
const modeButton = document.getElementById("mode") as HTMLButtonElement;
const heatmapButton = document.getElementById("heatmap") as HTMLButtonElement;
const tilesetInput = document.getElementById("tileset") as HTMLInputElement;
const tilePxInput = document.getElementById("tilepx") as HTMLInputElement;
const floorIdxInput = document.getElementById("flooridx") as HTMLInputElement;
const wallIdxInput = document.getElementById("wallidx") as HTMLInputElement;

const scene = new DungeonScene(app);

let mode: ViewMode = "3d";
modeButton.addEventListener("click", () => {
  mode = mode === "3d" ? "2d" : "3d";
  scene.setMode(mode);
  modeButton.textContent = mode === "3d" ? "Switch to 2D" : "Switch to 3D";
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

connectBridge(BRIDGE_URL, {
  onInit: loadInit,
  onState: loadState,
  onHeatmap: loadHeatmap,
  onTrust: loadTrust,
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
      setHeatmapVisible: (visible: boolean) => void;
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
  setHeatmapVisible: (visible) => scene.setHeatmapVisible(visible),
  setMode: (mode) => scene.setMode(mode),
  setCameraTile: (mode, x, y, rotationDeg, zoom) => scene.setCameraTile(mode, x, y, rotationDeg, zoom),
  setCameraVectors: (position, target) => scene.setCameraVectors(position, target),
  clearCamera: () => scene.clearCamera(),
};
