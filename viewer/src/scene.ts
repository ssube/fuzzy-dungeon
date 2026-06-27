import * as THREE from "three";

import { EYE_HEIGHT, MazeWalker } from "./maze";
import { defaultTextures, type DungeonTextures } from "./textures";
import type {
  EntityFrame,
  HeatmapFrame,
  InitFrame,
  KindName,
  ShapeName,
  StateFrame,
} from "./types";

const WALL = "#";
const WALL_HEIGHT = 3;

const KIND_COLOR: Record<KindName, number> = {
  hero: 0x4f9dff,
  monster: 0xff5a5a,
  treasure: 0xffd24a,
  door: 0x9b6b3a,
  other: 0x888888,
};

export type ViewMode = "2d" | "3d";

interface Tracked {
  mesh: THREE.Mesh;
  targetX: number;
  targetZ: number;
}

/** An explicit first-person pose that overrides the auto-walker (used for screenshots). */
interface ManualPose {
  position: THREE.Vector3;
  target: THREE.Vector3;
}

/** A focused top-down 2D pose: centre on a tile, rotate, and zoom to a half-extent. */
interface Manual2D {
  x: number;
  y: number;
  rotationDeg: number;
  zoom: number;
}

export class DungeonScene {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private perspective!: THREE.PerspectiveCamera;
  private ortho!: THREE.OrthographicCamera;
  private walker!: MazeWalker;
  private mode: ViewMode = "3d";
  private manual3d: ManualPose | null = null;
  private manual2d: Manual2D | null = null;

  private readonly tracked = new Map<string, Tracked>();
  private readonly shapeGeometry = new Map<string, THREE.BufferGeometry>();
  private textures: DungeonTextures = defaultTextures();
  private floorMat?: THREE.MeshStandardMaterial;
  private wallMat?: THREE.MeshStandardMaterial;
  private ceilMat?: THREE.MeshStandardMaterial;
  private heatmapMesh?: THREE.Mesh;
  private heatmapVisible = true;

  private readonly fog: THREE.Fog;
  private width = 0;
  private height = 0;
  private walkableCells = new Set<string>();
  private lastFrameTime = performance.now();

  constructor(private readonly container: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(window.devicePixelRatio);
    this.renderer.setSize(container.clientWidth, container.clientHeight);
    this.scene.background = new THREE.Color(0x05060d);
    this.fog = new THREE.Fog(0x05060d, 6, 26);
    this.scene.fog = this.fog;
    container.appendChild(this.renderer.domElement);

    this.scene.add(new THREE.AmbientLight(0xffffff, 0.55));
    const sun = new THREE.DirectionalLight(0xffffff, 0.8);
    sun.position.set(0.4, 1, 0.25);
    this.scene.add(sun);

    window.addEventListener("resize", () => this.onResize());
    this.animate();
  }

  init(frame: InitFrame): void {
    this.width = frame.width;
    this.height = frame.height;
    this.walkableCells = new Set();
    for (let y = 0; y < frame.height; y++) {
      const row = frame.tiles[y] ?? "";
      for (let x = 0; x < frame.width; x++) {
        if (row[x] !== WALL) this.walkableCells.add(`${x},${y}`);
      }
    }
    this.buildGeometry(frame);
    this.setupCameras();
  }

  update(frame: StateFrame): void {
    const seen = new Set<string>();
    for (const entity of frame.entities) {
      seen.add(entity.id);
      this.upsert(entity);
    }
    for (const [id, item] of this.tracked) {
      if (!seen.has(id)) {
        this.scene.remove(item.mesh);
        this.tracked.delete(id);
      }
    }
  }

  setMode(mode: ViewMode): void {
    this.mode = mode;
  }

  /**
   * Place the camera deterministically at a tile with a yaw in degrees
   * (0 = +X/east, 90 = +Z/south). In 3D this is a first-person pose; in 2D it
   * centres the top-down camera on the tile, rotates it, and zooms to ``zoom``
   * tiles of half-extent. Overrides the auto-walker until :meth:`clearCamera`.
   */
  setCameraTile(mode: ViewMode, x: number, y: number, rotationDeg: number, zoom = 8): void {
    this.setMode(mode);
    if (mode === "3d") {
      const position = new THREE.Vector3(x + 0.5, EYE_HEIGHT, y + 0.5);
      const rad = (rotationDeg * Math.PI) / 180;
      const target = position.clone().add(new THREE.Vector3(Math.cos(rad), 0, Math.sin(rad)));
      this.manual3d = { position, target };
    } else {
      this.manual2d = { x, y, rotationDeg, zoom };
      this.applyManual2d();
    }
  }

  /** Drive the 3D camera from raw vectors: a position and a look target. */
  setCameraVectors(position: [number, number, number], target: [number, number, number]): void {
    this.setMode("3d");
    this.manual3d = {
      position: new THREE.Vector3(...position),
      target: new THREE.Vector3(...target),
    };
  }

  /** Resume the automatic maze walk / full-map 2D overview. */
  clearCamera(): void {
    this.manual3d = null;
    this.manual2d = null;
    if (this.perspective) this.frameOrtho();
  }

  private applyManual2d(): void {
    if (!this.ortho || !this.manual2d) return;
    const { x, y, rotationDeg, zoom } = this.manual2d;
    const cx = x + 0.5;
    const cz = y + 0.5;
    const aspect = this.container.clientWidth / this.container.clientHeight;
    this.ortho.left = -zoom * aspect;
    this.ortho.right = zoom * aspect;
    this.ortho.top = zoom;
    this.ortho.bottom = -zoom;
    this.ortho.position.set(cx, 100, cz);
    const rad = (rotationDeg * Math.PI) / 180;
    this.ortho.up.set(Math.sin(rad), 0, -Math.cos(rad));
    this.ortho.lookAt(cx, 0, cz);
    this.ortho.updateProjectionMatrix();
  }

  /**
   * Overlay the success-weighted traversal heatmap as a low-res, translucent layer just above
   * the floor. One texel per tile (NearestFilter, so it reads as blocky cells); intensity in
   * ``[0, 1]`` maps to a cool→hot ramp with alpha, so zero cells stay fully transparent.
   */
  loadHeatmap(frame: HeatmapFrame): void {
    if (this.heatmapMesh) {
      this.scene.remove(this.heatmapMesh);
      this.heatmapMesh.geometry.dispose();
      (this.heatmapMesh.material as THREE.Material).dispose();
      this.heatmapMesh = undefined;
    }

    const { width, height, cells } = frame;
    const data = new Uint8Array(width * height * 4);
    for (let i = 0; i < width * height; i++) {
      const t = Math.max(0, Math.min(1, cells[i] ?? 0));
      data[i * 4 + 0] = Math.round(255 * Math.min(1, t * 1.5)); // red rises fastest
      data[i * 4 + 1] = Math.round(255 * Math.max(0, t * 1.4 - 0.4)); // green for the hot end
      data[i * 4 + 2] = Math.round(255 * Math.max(0, 0.35 - t)); // blue tints the cool end
      data[i * 4 + 3] = Math.round(255 * t * 0.75); // transparent where unvisited
    }
    const texture = new THREE.DataTexture(data, width, height, THREE.RGBAFormat);
    texture.flipY = true; // data row 0 (cell y=0) -> world z=0, aligning with entity placement
    texture.magFilter = THREE.NearestFilter;
    texture.minFilter = THREE.NearestFilter;
    texture.needsUpdate = true;

    const mesh = new THREE.Mesh(
      new THREE.PlaneGeometry(width, height),
      new THREE.MeshBasicMaterial({
        map: texture,
        transparent: true,
        opacity: 0.6, // semi-transparent so the floor and entities read through it
        depthWrite: false,
      }),
    );
    mesh.rotation.x = -Math.PI / 2;
    mesh.position.set(width / 2, 0.05, height / 2); // hover slightly above the floor
    mesh.visible = this.heatmapVisible;
    // renderOrder + a tiny lift keep it readable over the floor in both the 2D and 3D cameras
    // (it lives in the shared scene, so both the ortho and perspective passes draw it).
    mesh.renderOrder = 1;
    this.scene.add(mesh);
    this.heatmapMesh = mesh;
  }

  /** Toggle the traversal-heatmap overlay (applies to both the 2D and 3D views). */
  setHeatmapVisible(visible: boolean): void {
    this.heatmapVisible = visible;
    if (this.heatmapMesh) this.heatmapMesh.visible = visible;
  }

  /** Swap in new floor/wall/ceiling textures (procedural default or a picked tileset). */
  setTextures(textures: DungeonTextures): void {
    this.textures = textures;
    this.applyTextureRepeats();
    if (this.floorMat) this.floorMat.map = textures.floor;
    if (this.wallMat) this.wallMat.map = textures.wall;
    if (this.ceilMat) this.ceilMat.map = textures.ceiling;
    for (const mat of [this.floorMat, this.wallMat, this.ceilMat]) {
      if (mat) mat.needsUpdate = true;
    }
  }

  private applyTextureRepeats(): void {
    this.textures.floor.repeat.set(this.width, this.height);
    this.textures.ceiling.repeat.set(this.width, this.height);
    this.textures.wall.repeat.set(1, Math.round(WALL_HEIGHT));
  }

  private walkable = (x: number, y: number): boolean => this.walkableCells.has(`${x},${y}`);

  private buildGeometry(frame: InitFrame): void {
    this.applyTextureRepeats();

    this.floorMat = new THREE.MeshStandardMaterial({ map: this.textures.floor });
    this.ceilMat = new THREE.MeshStandardMaterial({ map: this.textures.ceiling, side: THREE.BackSide });
    this.wallMat = new THREE.MeshStandardMaterial({ map: this.textures.wall });

    const plane = new THREE.PlaneGeometry(this.width, this.height);
    const floor = new THREE.Mesh(plane, this.floorMat);
    floor.rotation.x = -Math.PI / 2;
    floor.position.set(this.width / 2, 0, this.height / 2);
    this.scene.add(floor);

    const ceiling = new THREE.Mesh(plane.clone(), this.ceilMat);
    ceiling.rotation.x = -Math.PI / 2;
    ceiling.position.set(this.width / 2, WALL_HEIGHT, this.height / 2);
    this.scene.add(ceiling);

    const wallCells: [number, number][] = [];
    for (let y = 0; y < frame.height; y++) {
      const row = frame.tiles[y] ?? "";
      for (let x = 0; x < frame.width; x++) {
        if (row[x] === WALL) wallCells.push([x, y]);
      }
    }
    const wallGeo = new THREE.BoxGeometry(1, WALL_HEIGHT, 1);
    const walls = new THREE.InstancedMesh(wallGeo, this.wallMat, wallCells.length);
    const m = new THREE.Matrix4();
    wallCells.forEach(([x, y], i) => {
      m.setPosition(x + 0.5, WALL_HEIGHT / 2, y + 0.5);
      walls.setMatrixAt(i, m);
    });
    walls.instanceMatrix.needsUpdate = true;
    this.scene.add(walls);
  }

  private geometryForShape(shape: ShapeName): THREE.BufferGeometry {
    if (!this.shapeGeometry.has(shape)) {
      let geo: THREE.BufferGeometry;
      if (shape === "sphere") geo = new THREE.SphereGeometry(0.35, 18, 12);
      else if (shape === "tube") geo = new THREE.CylinderGeometry(0.28, 0.28, 0.7, 18);
      else geo = new THREE.BoxGeometry(0.6, 0.7, 0.6);
      this.shapeGeometry.set(shape, geo);
    }
    return this.shapeGeometry.get(shape)!;
  }

  private upsert(entity: EntityFrame): void {
    let item = this.tracked.get(entity.id);
    if (!item) {
      const shape: ShapeName = entity.shape ?? "cube";
      const color = KIND_COLOR[entity.kind] ?? KIND_COLOR.other;
      const mesh = new THREE.Mesh(
        this.geometryForShape(shape),
        new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.15 }),
      );
      mesh.position.set(entity.x + 0.5, 0.35, entity.y + 0.5);
      this.scene.add(mesh);
      item = { mesh, targetX: entity.x + 0.5, targetZ: entity.y + 0.5 };
      this.tracked.set(entity.id, item);
    }
    item.targetX = entity.x + 0.5;
    item.targetZ = entity.y + 0.5;

    if (entity.hp !== undefined && entity.hp_max) {
      const ratio = Math.max(0.2, entity.hp / entity.hp_max);
      item.mesh.scale.y = ratio;
      item.mesh.position.y = 0.35 * ratio;
    }
  }

  private startCell(): [number, number] {
    for (let y = 0; y < this.height; y++) {
      for (let x = 0; x < this.width; x++) {
        if (this.walkable(x, y)) return [x, y];
      }
    }
    return [Math.floor(this.width / 2), Math.floor(this.height / 2)];
  }

  private setupCameras(): void {
    const aspect = this.container.clientWidth / this.container.clientHeight;
    this.perspective = new THREE.PerspectiveCamera(72, aspect, 0.05, 500);
    this.walker = new MazeWalker(this.walkable, this.startCell());
    this.ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 1000);
    this.frameOrtho();
  }

  /** Frame the orthographic camera over the whole map (the 2D overview). */
  private frameOrtho(): void {
    const aspect = this.container.clientWidth / this.container.clientHeight;
    const cx = this.width / 2;
    const cz = this.height / 2;
    const half = Math.max(this.width, this.height) / 2 + 1;
    this.ortho.left = -half * aspect;
    this.ortho.right = half * aspect;
    this.ortho.top = half;
    this.ortho.bottom = -half;
    this.ortho.position.set(cx, 100, cz);
    this.ortho.up.set(0, 0, -1);
    this.ortho.lookAt(cx, 0, cz);
    this.ortho.updateProjectionMatrix();
  }

  private animate = (): void => {
    requestAnimationFrame(this.animate);
    const now = performance.now();
    const dt = Math.min(0.05, (now - this.lastFrameTime) / 1000);
    this.lastFrameTime = now;

    for (const item of this.tracked.values()) {
      item.mesh.position.x += (item.targetX - item.mesh.position.x) * 0.2;
      item.mesh.position.z += (item.targetZ - item.mesh.position.z) * 0.2;
    }

    if (!this.perspective) return;
    if (this.mode === "3d") {
      this.scene.fog = this.fog; // atmospheric depth for the first-person maze
      if (this.manual3d) {
        this.perspective.position.copy(this.manual3d.position);
        this.perspective.lookAt(this.manual3d.target);
      } else {
        this.walker.update(dt, this.perspective);
      }
      this.renderer.render(this.scene, this.perspective);
    } else {
      this.scene.fog = null; // the top-down camera is far beyond fog range; keep it crisp
      this.renderer.render(this.scene, this.ortho);
    }
  };

  private onResize(): void {
    const w = this.container.clientWidth;
    const h = this.container.clientHeight;
    this.renderer.setSize(w, h);
    if (!this.perspective) return;
    this.perspective.aspect = w / h;
    this.perspective.updateProjectionMatrix();
    if (this.manual2d) this.applyManual2d();
    else this.frameOrtho();
  }
}
