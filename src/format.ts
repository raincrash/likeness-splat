// Reads the avatar file written by trainer/likeness_splat/export.py (layout documented there).

export interface AvatarHeader {
  version: number;
  count: number;
  triangleCount: number;
  identity: number[];
  expressionNames: string[];
  parts: string[];
  arrays: Record<string, { dtype: "uint32" | "float32" | "uint8" | "int8"; offset: number; shape: number[] }>;
  /** Dequantisation scale of `sh1`. */
  sh1Scale?: number;
  /** Per-expression correction of tracked weights: w' = w * gain + bias. */
  expressionCorrection?: { gain: number[]; bias: number[] };
  /** Expression-dependent colour: z = map · w (map is K x E), colour += Σ z_k D_k. */
  dynamicColor?: { map: number[][] };
  dynScale?: number;
  /** The training lens (vertical field of view, degrees) and camera distance (metres). */
  camera?: { fovY: number; distance: number };
  [extra: string]: unknown;
}

export interface SplatAvatar {
  header: AvatarHeader;
  /** Bound-triangle index per Gaussian. */
  tri: Uint32Array;
  /** Local mean, 3 per Gaussian (triangle units). */
  mean: Float32Array;
  /** Local rotation, unit quaternion (w x y z), 4 per Gaussian. */
  quat: Float32Array;
  /** Local scale (linear, triangle units), 3 per Gaussian. */
  scale: Float32Array;
  /** sRGB colour, 3 per Gaussian. */
  color: Uint8Array;
  /** Opacity 0..255. */
  opacity: Uint8Array;
  /** View-dependent colour, 9 per Gaussian (rows for d.x, d.y, d.z; RGB each), or null. */
  sh1: Float32Array | null;
  /** Mip-Splatting 3D smoothing radius per Gaussian (metres), or null. */
  filter3d: Float32Array | null;
  /** Expression-dependent colour directions, K x 3 per Gaussian, or null. */
  dyn: Float32Array | null;
}

const MAGIC = "LSPLAT01";

export function parseAvatar(buf: ArrayBuffer): SplatAvatar {
  const bytes = new Uint8Array(buf);
  const magic = String.fromCharCode(...bytes.subarray(0, 8));
  if (magic !== MAGIC) throw new Error(`not a likeness-splat avatar (magic "${magic}")`);
  const headerLen = new DataView(buf).getUint32(8, true);
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + headerLen))) as AvatarHeader;
  if (header.version !== 1) throw new Error(`unsupported avatar version ${header.version}`);
  const dataStart = 12 + headerLen;
  const n = header.count;
  const view = <T>(name: string, Ctor: { new (b: ArrayBuffer, o: number, l: number): T; BYTES_PER_ELEMENT: number }, per: number): T => {
    const a = header.arrays[name];
    if (!a) throw new Error(`avatar is missing array "${name}"`);
    const len = a.shape.reduce((x, y) => x * y, 1);
    if (len !== n * per) throw new Error(`avatar array "${name}" has ${len} values, expected ${n * per}`);
    const offset = dataStart + a.offset;
    if (offset % Ctor.BYTES_PER_ELEMENT) throw new Error(`avatar array "${name}" is misaligned`);
    return new Ctor(buf, offset, len);
  };
  return {
    header,
    tri: view("tri", Uint32Array, 1),
    mean: view("mean", Float32Array, 3),
    quat: view("quat", Float32Array, 4),
    scale: view("scale", Float32Array, 3),
    color: view("color", Uint8Array, 3),
    opacity: view("opacity", Uint8Array, 1),
    sh1: header.arrays.sh1 ? Float32Array.from(view("sh1", Int8Array, 9), (q) => (q / 127) * (header.sh1Scale ?? 1)) : null,
    filter3d: header.arrays.filter3d ? view("filter3d", Float32Array, 1) : null,
    dyn: header.arrays.dyn
      ? Float32Array.from(view("dyn", Int8Array, header.arrays.dyn.shape[1] * 3), (q) => (q / 127) * (header.dynScale ?? 1))
      : null,
  };
}

/** The bound triangles of an avatar: the ICT triangles of its parts, part by part (vertex indices, 3 each). */
export function boundTriangles(
  avatar: SplatAvatar,
  ictTris: ArrayLike<number>,
  parts: Record<string, { tris: [number, number] }>,
): Uint32Array {
  const out = new Uint32Array(avatar.header.triangleCount * 3);
  let o = 0;
  for (const name of avatar.header.parts) {
    const p = parts[name];
    if (!p) throw new Error(`the face model has no part "${name}"`);
    for (let t = p.tris[0]; t < p.tris[1]; t++, o += 3) {
      if (o >= out.length) throw new Error("avatar triangle count does not match the face model");
      out[o] = ictTris[t * 3];
      out[o + 1] = ictTris[t * 3 + 1];
      out[o + 2] = ictTris[t * 3 + 2];
    }
  }
  if (o !== out.length) throw new Error("avatar triangle count does not match the face model");
  return out;
}
