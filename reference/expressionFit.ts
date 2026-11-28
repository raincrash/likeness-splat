// REFERENCE IMPLEMENTATION, not used by the viewer. likeness-capture's Python port is parity-tested
// against this file (likeness-capture/tests/fixtures/ts_parity.ts); keep it in step with that port.
//
// Mouth and jaw weights fitted to MediaPipe's 2D landmarks.
//
// MediaPipe's blendshape scores under-report speech: on real footage the jaw can read ~0 while the mouth
// is visibly open. likeness compensates with gains tuned for stylised avatars, which don't match the face
// geometrically. A photoreal avatar needs weights that put the lips where they are in the image, so the
// mouth and jaw weights are refined by projecting likeness's landmark model, posed with them, through the
// (PnP-refined) perspective camera onto MediaPipe's 2D landmarks: projected Gauss-Newton with box
// constraints [0, 1] and a prior towards the tracked values, so shapes the landmarks barely see stay put.
// likeness-capture has a Python port of this fit.
import type { LandmarkModel, LikenessTracker } from "likeness";
import type { DatasetFrame } from "../src/dataset.js";
import { cameraFromHead, posedLandmarks, refinePose } from "./pnp.js";

type Cam = Pick<DatasetFrame, "R_wc" | "t_wc" | "fx" | "fy" | "cx" | "cy">;

/** ICT shapes refined from the landmarks: jaw, lips, cheeks. */
export const MOUTH_SHAPES = [
  "jawOpen", "jawForward", "jawLeft", "jawRight", "mouthClose", "mouthFunnel", "mouthPucker", "mouthLeft", "mouthRight",
  "mouthSmile_L", "mouthSmile_R", "mouthFrown_L", "mouthFrown_R", "mouthDimple_L", "mouthDimple_R",
  "mouthStretch_L", "mouthStretch_R", "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
  "mouthPress_L", "mouthPress_R", "mouthLowerDown_L", "mouthLowerDown_R", "mouthUpperUp_L", "mouthUpperUp_R",
];

export interface FitOptions {
  /** Shapes to refine (ICT names). Default MOUTH_SHAPES. */
  shapes?: readonly string[];
  /** Prior strength towards the tracked weight, in squared pixels per unit weight. Default 1500. */
  prior?: number;
  iterations?: number;
}

/**
 * Returns `weights` (ICT order, `names`) with the mouth and jaw shapes refit so the landmark model projects
 * through `cam` onto `observed` (pixels, 2 per landmark of `lm`).
 */
export function fitExpressions(
  cam: Cam,
  lm: LandmarkModel,
  names: readonly string[],
  weights: ArrayLike<number>,
  observed: ArrayLike<number>,
  opts: FitOptions = {},
): Float32Array {
  const shapes = (opts.shapes ?? MOUTH_SHAPES).filter((s) => names.includes(s) && lm.expressionNames.includes(s));
  const m = shapes.length;
  const w = Float32Array.from(weights);
  if (!m) return w;
  const wi = shapes.map((s) => names.indexOf(s));
  const prior0 = wi.map((i) => w[i]);
  const n3 = lm.count * 3, n = lm.count;
  const bases = shapes.map((s) => {
    const e = lm.expressionNames.indexOf(s);
    return lm.expressionBasis.subarray(e * n3, (e + 1) * n3);
  });
  const lambda = opts.prior ?? 1500;
  const R = cam.R_wc, t = cam.t_wc;
  const A = new Float64Array(m * m), g = new Float64Array(m), J = new Float64Array(2 * m);
  for (let it = 0; it < (opts.iterations ?? 8); it++) {
    const p = posedLandmarks(lm, names, w);
    A.fill(0);
    g.fill(0);
    for (let l = 0; l < n; l++) {
      const x = p[l * 3], y = p[l * 3 + 1], z = p[l * 3 + 2];
      const X = R[0] * x + R[1] * y + R[2] * z + t[0], Y = R[3] * x + R[4] * y + R[5] * z + t[1], Z = R[6] * x + R[7] * y + R[8] * z + t[2];
      if (Z <= 1e-6) continue;
      const iz = 1 / Z;
      const ru = cam.fx * X * iz + cam.cx - observed[l * 2];
      const rv = cam.fy * Y * iz + cam.cy - observed[l * 2 + 1];
      for (let j = 0; j < m; j++) {
        const b = bases[j], bx = b[l * 3], by = b[l * 3 + 1], bz = b[l * 3 + 2];
        const dX = R[0] * bx + R[1] * by + R[2] * bz, dY = R[3] * bx + R[4] * by + R[5] * bz, dZ = R[6] * bx + R[7] * by + R[8] * bz;
        J[j * 2] = cam.fx * (dX * iz - X * dZ * iz * iz);
        J[j * 2 + 1] = cam.fy * (dY * iz - Y * dZ * iz * iz);
      }
      for (let a = 0; a < m; a++) {
        const ja = J[a * 2], jb = J[a * 2 + 1];
        if (!ja && !jb) continue;
        g[a] += ja * ru + jb * rv;
        for (let c = a; c < m; c++) A[a * m + c] += ja * J[c * 2] + jb * J[c * 2 + 1];
      }
    }
    for (let a = 0; a < m; a++) {
      for (let c = 0; c < a; c++) A[a * m + c] = A[c * m + a];
      A[a * m + a] += lambda;
      g[a] += lambda * (w[wi[a]] - prior0[a]);
    }
    const step = solve(A, g, m);
    if (!step) break;
    let moved = 0;
    for (let a = 0; a < m; a++) {
      const v = Math.min(1, Math.max(0, w[wi[a]] - step[a]));
      moved = Math.max(moved, Math.abs(v - w[wi[a]]));
      w[wi[a]] = v;
    }
    if (moved < 1e-4) break;
  }
  return w;
}

/**
 * The full refinement for one tracked frame: camera from likeness's head pose, PnP, the expression fit,
 * and PnP again with the refit mouth. `observed` holds MediaPipe's 2D landmarks (pixels) in `lm` order.
 */
export function refineFrame(
  head: { rotation: readonly number[]; position: readonly number[] },
  tracker: Pick<LikenessTracker, "landmarks" | "ictNames" | "ictWeights" | "focalPx">,
  observed: Float32Array,
  width: number,
  height: number,
  principal?: [number, number],
  fitMouth = false,
): { cam: Cam; weights: Float32Array } {
  const lm = tracker.landmarks;
  let cam: Cam = cameraFromHead(head, tracker.focalPx, width, height, { x: 0, y: 0, size: 1, out: 1 });
  if (principal) [cam.cx, cam.cy] = principal;
  cam = refinePose(cam, posedLandmarks(lm, tracker.ictNames, tracker.ictWeights), observed);
  // The mouth refit is optional: on INSTA it improved the landmark fit (3.8 -> 3.5 px) but not the trained
  // avatar, so it is off by default and the avatar is driven with likeness's weights as they are.
  if (!fitMouth) return { cam, weights: Float32Array.from(tracker.ictWeights) };
  const weights = fitExpressions(cam, lm, tracker.ictNames, tracker.ictWeights, observed);
  cam = refinePose(cam, posedLandmarks(lm, tracker.ictNames, weights), observed);
  return { cam, weights };
}

/** MediaPipe's 2D landmarks (normalized) as pixels, in the landmark model's order. */
export function observedLandmarks(lm: LandmarkModel, normalized: readonly { x: number; y: number }[], width: number, height: number): Float32Array {
  const out = new Float32Array(lm.count * 2);
  lm.mpIndex.forEach((mp, i) => {
    out[i * 2] = normalized[mp].x * width;
    out[i * 2 + 1] = normalized[mp].y * height;
  });
  return out;
}

/** Solves the symmetric m x m system A x = b (Gaussian elimination, partial pivoting); null if singular. */
function solve(A: Float64Array, b: Float64Array, m: number): Float64Array | null {
  const M = new Float64Array(m * (m + 1));
  for (let r = 0; r < m; r++) {
    for (let c = 0; c < m; c++) M[r * (m + 1) + c] = A[r * m + c];
    M[r * (m + 1) + m] = b[r];
  }
  const W = m + 1;
  for (let c = 0; c < m; c++) {
    let p = c;
    for (let r = c + 1; r < m; r++) if (Math.abs(M[r * W + c]) > Math.abs(M[p * W + c])) p = r;
    if (Math.abs(M[p * W + c]) < 1e-18) return null;
    if (p !== c) for (let k = 0; k < W; k++) [M[c * W + k], M[p * W + k]] = [M[p * W + k], M[c * W + k]];
    for (let r = c + 1; r < m; r++) {
      const f = M[r * W + c] / M[c * W + c];
      if (!f) continue;
      for (let k = c; k < W; k++) M[r * W + k] -= f * M[c * W + k];
    }
  }
  const x = new Float64Array(m);
  for (let r = m - 1; r >= 0; r--) {
    let s = M[r * W + m];
    for (let k = r + 1; k < m; k++) s -= M[r * W + k] * x[k];
    x[r] = s / M[r * W + r];
  }
  return x;
}
