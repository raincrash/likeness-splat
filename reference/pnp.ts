// REFERENCE IMPLEMENTATION, not used by the viewer. likeness-capture's Python port is parity-tested
// against this file (likeness-capture/tests/fixtures/ts_parity.ts); keep it in step with that port.
//
// Perspective pose refinement (PnP) for tracked frames.
//
// likeness's head pose comes from a similarity fit that also uses MediaPipe's landmark depths, which
// are only relative: the face's distance (and so its projected size) can be off by 10-25%. Training
// needs the mesh to land on the pixels, so each tracked camera is refined against MediaPipe's 2D
// landmarks, which are accurate, with the landmark model posed by the frame's expression weights:
// Gauss-Newton (Levenberg-damped) over rotation and translation, focal length fixed.
import type { LandmarkModel } from "likeness";
import type { DatasetFrame } from "../src/dataset.js";

type Cam = Pick<DatasetFrame, "R_wc" | "t_wc" | "fx" | "fy" | "cx" | "cy">;

/** Landmark positions (model space, metres) for expression weights given by name. */
export function posedLandmarks(lm: LandmarkModel, names: readonly string[], weights: ArrayLike<number>): Float32Array {
  const n3 = lm.count * 3;
  const out = Float32Array.from(lm.base);
  lm.expressionNames.forEach((name, e) => {
    const i = names.indexOf(name);
    const w = i >= 0 ? weights[i] : 0;
    if (!w) return;
    const basis = lm.expressionBasis.subarray(e * n3, (e + 1) * n3);
    for (let k = 0; k < n3; k++) out[k] += w * basis[k];
  });
  return out;
}

/** Mean reprojection error (pixels) of `points` (model space) against `observed` (pixels, 2 per point). */
export function reprojectionError(cam: Cam, points: ArrayLike<number>, observed: ArrayLike<number>): number {
  const R = cam.R_wc, t = cam.t_wc, n = observed.length / 2;
  let e = 0;
  for (let i = 0; i < n; i++) {
    const x = points[i * 3], y = points[i * 3 + 1], z = points[i * 3 + 2];
    const X = R[0] * x + R[1] * y + R[2] * z + t[0], Y = R[3] * x + R[4] * y + R[5] * z + t[1], Z = R[6] * x + R[7] * y + R[8] * z + t[2];
    e += Math.hypot((cam.fx * X) / Z + cam.cx - observed[i * 2], (cam.fy * Y) / Z + cam.cy - observed[i * 2 + 1]);
  }
  return e / n;
}

/**
 * Refines `cam`'s rotation and translation so `points` (model space) project onto `observed` (pixels).
 * Returns a new camera; intrinsics are kept.
 */
export function refinePose(cam: Cam, points: ArrayLike<number>, observed: ArrayLike<number>, iterations = 15): Cam {
  const n = observed.length / 2;
  const { fx, fy, cx, cy } = cam;
  const H = new Float64Array(36), g = new Float64Array(6);

  /** Squared reprojection cost at (R, t); with `normal`, also fills H = J^T J and g = J^T r. */
  const evaluate = (R: number[], t: number[], normal: boolean): number => {
    if (normal) { H.fill(0); g.fill(0); }
    let cost = 0;
    for (let i = 0; i < n; i++) {
      const px = points[i * 3], py = points[i * 3 + 1], pz = points[i * 3 + 2];
      const qx = R[0] * px + R[1] * py + R[2] * pz, qy = R[3] * px + R[4] * py + R[5] * pz, qz = R[6] * px + R[7] * py + R[8] * pz;
      const X = qx + t[0], Y = qy + t[1], Z = qz + t[2];
      if (Z <= 1e-6) return Infinity;
      const iz = 1 / Z;
      const ru = fx * X * iz + cx - observed[i * 2];
      const rv = fy * Y * iz + cy - observed[i * 2 + 1];
      cost += ru * ru + rv * rv;
      if (!normal) continue;
      // du/dX = (fx/Z, 0, -fx X/Z^2), dv/dX = (0, fy/Z, -fy Y/Z^2). Left perturbation exp([w]) R p:
      // dX/dw = -[q]x = [[0, qz, -qy], [-qz, 0, qx], [qy, -qx, 0]], dX/dt = I.
      const a0 = fx * iz, a2 = -fx * X * iz * iz, b1 = fy * iz, b2 = -fy * Y * iz * iz;
      const Ju = [a2 * qy, a0 * qz - a2 * qx, -a0 * qy, a0, 0, a2];
      const Jv = [-b1 * qz + b2 * qy, -b2 * qx, b1 * qx, 0, b1, b2];
      for (let a = 0; a < 6; a++) {
        g[a] += Ju[a] * ru + Jv[a] * rv;
        for (let b = a; b < 6; b++) H[a * 6 + b] += Ju[a] * Ju[b] + Jv[a] * Jv[b];
      }
    }
    if (normal) for (let a = 0; a < 6; a++) for (let b = 0; b < a; b++) H[a * 6 + b] = H[b * 6 + a];
    return cost;
  };

  let R = cam.R_wc.slice(), t = cam.t_wc.slice();
  let cost = evaluate(R, t, true);
  let lambda = 1e-3;
  for (let it = 0; it < iterations && Number.isFinite(cost); it++) {
    const A = Float64Array.from(H);
    for (let a = 0; a < 6; a++) A[a * 6 + a] *= 1 + lambda;
    const step = solve6(A, Float64Array.from(g, (v) => -v));
    if (!step) break;
    const Rn = rotate(step[0], step[1], step[2], R);
    const tn = [t[0] + step[3], t[1] + step[4], t[2] + step[5]];
    const c = evaluate(Rn, tn, false);
    if (c < cost) {
      R = Rn; t = tn; lambda = Math.max(lambda / 3, 1e-9);
      const done = cost - c < 1e-10 * cost;
      cost = evaluate(R, t, true);
      if (done) break;
    } else {
      lambda *= 10;
    }
  }
  return { ...cam, R_wc: R, t_wc: t };
}

/** exp([w]) R for a rotation vector w and a row-major 3x3 R. */
function rotate(wx: number, wy: number, wz: number, R: number[]): number[] {
  const th = Math.hypot(wx, wy, wz);
  if (th < 1e-15) return R.slice();
  const kx = wx / th, ky = wy / th, kz = wz / th, s = Math.sin(th), c1 = 1 - Math.cos(th);
  const E = [
    1 + c1 * (kx * kx - 1), -s * kz + c1 * kx * ky, s * ky + c1 * kx * kz,
    s * kz + c1 * kx * ky, 1 + c1 * (ky * ky - 1), -s * kx + c1 * ky * kz,
    -s * ky + c1 * kx * kz, s * kx + c1 * ky * kz, 1 + c1 * (kz * kz - 1),
  ];
  const out = new Array<number>(9);
  for (let r = 0; r < 3; r++) for (let k = 0; k < 3; k++) out[r * 3 + k] = E[r * 3] * R[k] + E[r * 3 + 1] * R[3 + k] + E[r * 3 + 2] * R[6 + k];
  return out;
}

/** Solves the 6x6 system A x = b (Gaussian elimination, partial pivoting); null if singular. */
function solve6(A: Float64Array, b: Float64Array): number[] | null {
  const M = Array.from({ length: 6 }, (_, r) => [...A.subarray(r * 6, r * 6 + 6), b[r]]);
  for (let c = 0; c < 6; c++) {
    let p = c;
    for (let r = c + 1; r < 6; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (Math.abs(M[p][c]) < 1e-18) return null;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = c + 1; r < 6; r++) {
      const f = M[r][c] / M[c][c];
      for (let k = c; k < 7; k++) M[r][k] -= f * M[c][k];
    }
  }
  const x = new Array(6).fill(0);
  for (let r = 5; r >= 0; r--) {
    let s = M[r][6];
    for (let k = r + 1; k < 6; k++) s -= M[r][k] * x[k];
    x[r] = s / M[r][r];
  }
  return x;
}

function quatToMat([x, y, z, w]: readonly number[]): number[] {
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
  ];
}

/**
 * The dataset camera of a tracked frame. likeness's head pose maps model points to camera space
 * (x right, y up, z towards the camera, metres); OpenCV flips y and z. Intrinsics: the tracker's focal
 * length (from its assumed field of view), principal point at the image centre, then the square crop
 * (x, y, size in video pixels) resized to `out` pixels.
 */
export function cameraFromHead(
  head: { rotation: readonly number[]; position: readonly number[] },
  focalPx: number,
  videoWidth: number,
  videoHeight: number,
  crop: { x: number; y: number; size: number; out: number },
): Pick<DatasetFrame, "R_wc" | "t_wc" | "fx" | "fy" | "cx" | "cy"> {
  const R = quatToMat(head.rotation);
  const p = head.position;
  const s = crop.out / crop.size;
  return {
    R_wc: [R[0], R[1], R[2], -R[3], -R[4], -R[5], -R[6], -R[7], -R[8]],
    t_wc: [p[0], -p[1], -p[2]],
    fx: focalPx * s,
    fy: focalPx * s,
    cx: (videoWidth / 2 - crop.x) * s,
    cy: (videoHeight / 2 - crop.y) * s,
  };
}
