import * as THREE from "three";

export interface TilesetOptions {
  tilePx: number; // <= 0 means "use the whole image as one tile"
  floorIndex: number;
  wallIndex: number;
}

export interface DungeonTextures {
  floor: THREE.Texture;
  wall: THREE.Texture;
  ceiling: THREE.Texture;
}

function canvas(size = 64): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const c = document.createElement("canvas");
  c.width = c.height = size;
  return [c, c.getContext("2d")!];
}

function texture(c: HTMLCanvasElement): THREE.Texture {
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.magFilter = THREE.NearestFilter;
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

/** Procedural brick wall, stone floor, and dark ceiling — the default Maze look. */
export function defaultTextures(): DungeonTextures {
  const [wc, wx] = canvas();
  wx.fillStyle = "#6b3a2e";
  wx.fillRect(0, 0, 64, 64);
  wx.fillStyle = "#7d4636";
  const bh = 16;
  for (let row = 0; row < 4; row++) {
    const offset = row % 2 ? 16 : 0;
    for (let bx = -16; bx < 64; bx += 32) {
      wx.fillRect(bx + offset + 1, row * bh + 1, 30, bh - 2);
    }
  }

  const [fc, fx] = canvas();
  fx.fillStyle = "#2c3050";
  fx.fillRect(0, 0, 64, 64);
  fx.fillStyle = "#262a47";
  for (let y = 0; y < 64; y += 16) {
    for (let x = (y % 32) ? 0 : 16; x < 64; x += 32) {
      fx.fillRect(x, y, 16, 16);
    }
  }

  const [cc, cx] = canvas();
  cx.fillStyle = "#14162a";
  cx.fillRect(0, 0, 64, 64);

  return { floor: texture(fc), wall: texture(wc), ceiling: texture(cc) };
}

function cropTile(img: HTMLImageElement, tilePx: number, index: number): THREE.Texture {
  const cols = Math.max(1, Math.floor(img.width / tilePx));
  const [c, ctx] = canvas(tilePx);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(
    img,
    (index % cols) * tilePx,
    Math.floor(index / cols) * tilePx,
    tilePx,
    tilePx,
    0,
    0,
    tilePx,
    tilePx,
  );
  return texture(c);
}

function wholeImage(img: HTMLImageElement): THREE.Texture {
  const c = document.createElement("canvas");
  c.width = img.width;
  c.height = img.height;
  c.getContext("2d")!.drawImage(img, 0, 0);
  return texture(c);
}

/** Build floor/wall/ceiling textures from a user-picked tileset image. */
export function tilesetTextures(img: HTMLImageElement, opts: TilesetOptions): DungeonTextures {
  if (opts.tilePx <= 0) {
    const tex = wholeImage(img);
    return { floor: tex, wall: tex.clone(), ceiling: tex.clone() };
  }
  const floor = cropTile(img, opts.tilePx, opts.floorIndex);
  const wall = cropTile(img, opts.tilePx, opts.wallIndex);
  return { floor, wall, ceiling: floor.clone() };
}
