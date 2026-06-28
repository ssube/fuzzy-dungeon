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
const ENTITY_CENTER_Y = 0.37;
const HEATMAP_Y = 0.012;
const HEALTH_BAR_Y = 0.98;
const HEALTH_BAR_WIDTH = 0.68;

const KIND_COLOR: Record<KindName, number> = {
  hero: 0x4f9dff,
  monster: 0xff5a5a,
  treasure: 0xffd24a,
  door: 0x23d6c8,
  other: 0x888888,
};
const OPEN_DOOR_COLOR = 0x7ee8df;

export type ViewMode = "2d" | "3d";

const LOOK_SENSITIVITY = 0.003;
const MOVE_SPEED = 3.2;
const RUN_MULTIPLIER = 1.8;
const PITCH_LIMIT = Math.PI / 2 - 0.08;

interface HealthBar {
  group: THREE.Group;
  fill: THREE.Mesh<THREE.PlaneGeometry, THREE.MeshBasicMaterial>;
  fillMaterial: THREE.MeshBasicMaterial;
}

interface Tracked {
  mesh: THREE.Mesh;
  targetX: number;
  targetZ: number;
  baseColor: THREE.Color;
  health?: HealthBar;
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

interface FreeCamera {
  enabled: boolean;
  position: THREE.Vector3;
  yaw: number;
  pitch: number;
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
  private freeCamera: FreeCamera = {
    enabled: false,
    position: new THREE.Vector3(0.5, EYE_HEIGHT, 0.5),
    yaw: 0,
    pitch: 0,
  };
  private draggingLook = false;
  private readonly pressedKeys = new Set<string>();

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
    this.renderer.domElement.tabIndex = 0;

    this.scene.add(new THREE.AmbientLight(0xffffff, 0.55));
    const sun = new THREE.DirectionalLight(0xffffff, 0.8);
    sun.position.set(0.4, 1, 0.25);
    this.scene.add(sun);

    window.addEventListener("resize", () => this.onResize());
    window.addEventListener("keydown", this.onKeyDown);
    window.addEventListener("keyup", this.onKeyUp);
    this.renderer.domElement.addEventListener("pointerdown", this.onPointerDown);
    window.addEventListener("pointermove", this.onPointerMove);
    window.addEventListener("pointerup", this.onPointerUp);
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
        if (item.health) this.scene.remove(item.health.group);
        this.tracked.delete(id);
      }
    }
  }

  setMode(mode: ViewMode): void {
    this.mode = mode;
    if (mode !== "3d") this.draggingLook = false;
  }

  setCameraControlEnabled(enabled: boolean): void {
    this.freeCamera.enabled = enabled;
    this.draggingLook = false;
    this.pressedKeys.clear();
    if (enabled) {
      this.manual3d = null;
      this.syncFreeCameraFromPerspective();
      this.renderer.domElement.focus();
    }
  }

  cameraControlEnabled(): boolean {
    return this.freeCamera.enabled;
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
      this.freeCamera.enabled = false;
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
    this.freeCamera.enabled = false;
    this.manual3d = {
      position: new THREE.Vector3(...position),
      target: new THREE.Vector3(...target),
    };
  }

  /** Resume the automatic maze walk / full-map 2D overview. */
  clearCamera(): void {
    this.manual3d = null;
    this.manual2d = null;
    this.freeCamera.enabled = false;
    this.draggingLook = false;
    this.pressedKeys.clear();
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
    mesh.position.set(width / 2, HEATMAP_Y, height / 2); // hover just above the floor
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
    const color = this.entityColor(entity);
    if (!item) {
      const shape: ShapeName = entity.shape ?? "cube";
      const baseColor = new THREE.Color(color);
      const mesh = new THREE.Mesh(
        this.geometryForShape(shape),
        new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.15 }),
      );
      mesh.position.set(entity.x + 0.5, ENTITY_CENTER_Y, entity.y + 0.5);
      this.scene.add(mesh);
      item = { mesh, targetX: entity.x + 0.5, targetZ: entity.y + 0.5, baseColor };
      this.tracked.set(entity.id, item);
    }
    item.baseColor.set(color);
    item.targetX = entity.x + 0.5;
    item.targetZ = entity.y + 0.5;

    if (entity.hp !== undefined && entity.hp_max) {
      const ratio = THREE.MathUtils.clamp(entity.hp / entity.hp_max, 0, 1);
      const material = item.mesh.material as THREE.MeshStandardMaterial;
      const damaged = item.baseColor.clone().lerp(new THREE.Color(0x120000), 1 - ratio);
      material.color.copy(damaged);
      material.emissive.copy(damaged);
      material.emissiveIntensity = 0.08 + ratio * 0.16;
      material.needsUpdate = true;
      const health = item.health ?? this.createHealthBar();
      item.health = health;
      health.fill.scale.x = Math.max(0.02, ratio);
      health.fill.position.x = -(HEALTH_BAR_WIDTH * (1 - ratio)) / 2;
      health.fillMaterial.color.set(this.healthColor(ratio));
      health.group.visible = true;
    } else if (item.health) {
      item.health.group.visible = false;
    }
    item.mesh.scale.set(1, 1, 1);
    item.mesh.position.y = ENTITY_CENTER_Y;
  }

  private entityColor(entity: EntityFrame): number {
    if (entity.kind === "door" && entity.open) return OPEN_DOOR_COLOR;
    return KIND_COLOR[entity.kind] ?? KIND_COLOR.other;
  }

  private createHealthBar(): HealthBar {
    const group = new THREE.Group();
    const background = new THREE.Mesh(
      new THREE.PlaneGeometry(HEALTH_BAR_WIDTH + 0.08, 0.11),
      new THREE.MeshBasicMaterial({
        color: 0x05060d,
        depthTest: false,
        depthWrite: false,
      }),
    );
    const fillMaterial = new THREE.MeshBasicMaterial({
      color: 0x6fe39a,
      depthTest: false,
      depthWrite: false,
    });
    const fill = new THREE.Mesh(new THREE.PlaneGeometry(HEALTH_BAR_WIDTH, 0.065), fillMaterial);
    fill.position.z = 0.001;
    group.add(background, fill);
    group.renderOrder = 20;
    this.scene.add(group);
    return { group, fill, fillMaterial };
  }

  private healthColor(ratio: number): number {
    if (ratio > 0.55) return 0x6fe39a;
    if (ratio > 0.25) return 0xffd24a;
    return 0xff5a5a;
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
    const [x, y] = this.startCell();
    this.freeCamera.position.set(x + 0.5, EYE_HEIGHT, y + 0.5);
    this.perspective.position.copy(this.freeCamera.position);
    this.perspective.lookAt(this.freeCamera.position.clone().add(new THREE.Vector3(1, 0, 0)));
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
      } else if (this.freeCamera.enabled) {
        this.updateFreeCamera(dt);
      } else {
        this.walker.update(dt, this.perspective);
      }
      this.updateHealthBars(this.perspective);
      this.renderer.render(this.scene, this.perspective);
    } else {
      this.scene.fog = null; // the top-down camera is far beyond fog range; keep it crisp
      this.updateHealthBars(this.ortho);
      this.renderer.render(this.scene, this.ortho);
    }
  };

  private updateHealthBars(camera: THREE.Camera): void {
    for (const item of this.tracked.values()) {
      if (!item.health || !item.health.group.visible) continue;
      item.health.group.position.set(item.mesh.position.x, HEALTH_BAR_Y, item.mesh.position.z);
      item.health.group.lookAt(camera.position);
    }
  }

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

  private onKeyDown = (event: KeyboardEvent): void => {
    if (!this.acceptsCameraInput(event.target)) return;
    if (this.mode === "3d" && this.freeCamera.enabled && this.isMovementKey(event.code)) {
      this.pressedKeys.add(event.code);
      event.preventDefault();
    }
  };

  private onKeyUp = (event: KeyboardEvent): void => {
    this.pressedKeys.delete(event.code);
  };

  private onPointerDown = (event: PointerEvent): void => {
    if (this.mode !== "3d" || !this.freeCamera.enabled || this.manual3d) return;
    this.draggingLook = true;
    this.renderer.domElement.focus();
    this.renderer.domElement.setPointerCapture(event.pointerId);
    event.preventDefault();
  };

  private onPointerMove = (event: PointerEvent): void => {
    if (!this.draggingLook || this.mode !== "3d" || !this.freeCamera.enabled) return;
    this.freeCamera.yaw += event.movementX * LOOK_SENSITIVITY;
    this.freeCamera.pitch = THREE.MathUtils.clamp(
      this.freeCamera.pitch - event.movementY * LOOK_SENSITIVITY,
      -PITCH_LIMIT,
      PITCH_LIMIT,
    );
  };

  private onPointerUp = (): void => {
    this.draggingLook = false;
  };

  private acceptsCameraInput(target: EventTarget | null): boolean {
    if (!(target instanceof HTMLElement)) return true;
    return !["INPUT", "SELECT", "TEXTAREA", "BUTTON"].includes(target.tagName);
  }

  private isMovementKey(code: string): boolean {
    return [
      "KeyW",
      "KeyA",
      "KeyS",
      "KeyD",
      "KeyQ",
      "KeyE",
      "ArrowUp",
      "ArrowLeft",
      "ArrowDown",
      "ArrowRight",
      "ShiftLeft",
      "ShiftRight",
    ].includes(code);
  }

  private syncFreeCameraFromPerspective(): void {
    if (!this.perspective) return;
    const pos = this.validCameraPosition(this.perspective.position)
      ? this.perspective.position
      : this.freeCamera.position;
    this.freeCamera.position.copy(pos);

    const direction = new THREE.Vector3();
    this.perspective.getWorldDirection(direction);
    if (direction.lengthSq() > 0) {
      this.freeCamera.yaw = Math.atan2(direction.z, direction.x);
      this.freeCamera.pitch = Math.asin(THREE.MathUtils.clamp(direction.y, -1, 1));
    }
  }

  private updateFreeCamera(dt: number): void {
    const forward = new THREE.Vector3(Math.cos(this.freeCamera.yaw), 0, Math.sin(this.freeCamera.yaw));
    const right = new THREE.Vector3(-forward.z, 0, forward.x);
    const movement = new THREE.Vector3();

    if (this.pressedKeys.has("KeyW") || this.pressedKeys.has("ArrowUp")) movement.add(forward);
    if (this.pressedKeys.has("KeyS") || this.pressedKeys.has("ArrowDown")) movement.sub(forward);
    if (this.pressedKeys.has("KeyD") || this.pressedKeys.has("ArrowRight")) movement.add(right);
    if (this.pressedKeys.has("KeyA") || this.pressedKeys.has("ArrowLeft")) movement.sub(right);

    if (movement.lengthSq() > 0) {
      movement.normalize().multiplyScalar(
        MOVE_SPEED *
          (this.pressedKeys.has("ShiftLeft") || this.pressedKeys.has("ShiftRight") ? RUN_MULTIPLIER : 1) *
          dt,
      );
      this.moveFreeCamera(movement);
    }
    if (this.pressedKeys.has("KeyQ")) this.freeCamera.position.y = Math.max(0.4, this.freeCamera.position.y - MOVE_SPEED * dt);
    if (this.pressedKeys.has("KeyE")) this.freeCamera.position.y = Math.min(WALL_HEIGHT - 0.2, this.freeCamera.position.y + MOVE_SPEED * dt);

    const look = new THREE.Vector3(
      Math.cos(this.freeCamera.pitch) * Math.cos(this.freeCamera.yaw),
      Math.sin(this.freeCamera.pitch),
      Math.cos(this.freeCamera.pitch) * Math.sin(this.freeCamera.yaw),
    );
    this.perspective.position.copy(this.freeCamera.position);
    this.perspective.lookAt(this.freeCamera.position.clone().add(look));
  }

  private moveFreeCamera(delta: THREE.Vector3): void {
    const next = this.freeCamera.position.clone().add(delta);
    if (this.validCameraPosition(next)) {
      this.freeCamera.position.copy(next);
      return;
    }

    const slideX = this.freeCamera.position.clone().add(new THREE.Vector3(delta.x, 0, 0));
    if (this.validCameraPosition(slideX)) this.freeCamera.position.x = slideX.x;
    const slideZ = this.freeCamera.position.clone().add(new THREE.Vector3(0, 0, delta.z));
    if (this.validCameraPosition(slideZ)) this.freeCamera.position.z = slideZ.z;
  }

  private validCameraPosition(position: THREE.Vector3): boolean {
    return this.walkable(Math.floor(position.x), Math.floor(position.z));
  }
}
