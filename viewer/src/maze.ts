import * as THREE from "three";

export const EYE_HEIGHT = 1.6;
const SPEED = 2.4; // cells per second

type Dir = [number, number];
const DIRS: Dir[] = [
  [1, 0],
  [0, 1],
  [-1, 0],
  [0, -1],
];

function smoothstep(t: number): number {
  return t * t * (3 - 2 * t);
}

/**
 * Drives the 3D camera on an automatic walk through the maze corridors, in the
 * spirit of the Windows 3D Maze screensaver: glide cell-to-cell, prefer going
 * straight, turn at junctions, and reverse only at dead ends.
 */
export class MazeWalker {
  private cx: number;
  private cy: number;
  private dir: Dir;
  private from: THREE.Vector3;
  private to: THREE.Vector3;
  private t = 0;
  private heading: THREE.Vector3;

  constructor(
    private readonly walkable: (x: number, y: number) => boolean,
    start: [number, number],
  ) {
    this.cx = start[0];
    this.cy = start[1];
    this.dir = this.pickDir(null) ?? [1, 0];
    this.from = this.cellCenter(this.cx, this.cy);
    this.to = this.cellCenter(this.cx + this.dir[0], this.cy + this.dir[1]);
    this.heading = new THREE.Vector3(this.dir[0], 0, this.dir[1]);
  }

  private cellCenter(x: number, y: number): THREE.Vector3 {
    return new THREE.Vector3(x + 0.5, EYE_HEIGHT, y + 0.5);
  }

  private pickDir(incoming: Dir | null): Dir | null {
    const options = DIRS.filter(([dx, dy]) => this.walkable(this.cx + dx, this.cy + dy));
    if (options.length === 0) return null;
    const back = incoming ? [-incoming[0], -incoming[1]] : null;
    const forward = options.filter(([dx, dy]) => !(back && dx === back[0] && dy === back[1]));
    const pool = forward.length > 0 ? forward : options; // dead end => allow reversing
    // Bias toward continuing straight ahead when possible.
    const straight = pool.find(([dx, dy]) => incoming && dx === incoming[0] && dy === incoming[1]);
    if (straight && Math.random() < 0.7) return straight;
    return pool[Math.floor(Math.random() * pool.length)];
  }

  update(dt: number, camera: THREE.Camera): void {
    this.t += dt * SPEED;
    while (this.t >= 1) {
      this.t -= 1;
      this.cx += this.dir[0];
      this.cy += this.dir[1];
      const next = this.pickDir(this.dir) ?? [-this.dir[0], -this.dir[1]];
      this.dir = next;
      this.from = this.cellCenter(this.cx, this.cy);
      this.to = this.cellCenter(this.cx + this.dir[0], this.cy + this.dir[1]);
    }

    const pos = this.from.clone().lerp(this.to, smoothstep(this.t));
    camera.position.copy(pos);

    // Smoothly rotate the heading toward the current direction and look that way.
    this.heading.lerp(new THREE.Vector3(this.dir[0], 0, this.dir[1]), 0.15);
    camera.lookAt(pos.clone().add(this.heading));
  }
}
