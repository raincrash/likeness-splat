// src/binding.ts against trainer/likeness_splat/binding.py (fixture written by trainer/tests/test_binding.py):
// the viewer must place every Gaussian exactly where the trainer did.
import { readFileSync } from "node:fs";
import { allocFrames, localCovariances, placeGaussians, triangleFrames } from "../src/binding.js";

const fx = JSON.parse(readFileSync("tests/fixtures/binding.json", "utf8"));
let failures = 0;
function check(name: string, ok: boolean, detail = "") {
  console.log(`${ok ? "ok  " : "FAIL"} ${name}${detail ? ` (${detail})` : ""}`);
  if (!ok) failures++;
}
const maxDiff = (a: ArrayLike<number>, b: number[]) => {
  let m = 0;
  for (let i = 0; i < b.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
};

const nT = fx.tris.length / 3;
const frames = allocFrames(nT);
triangleFrames(fx.verts, fx.tris, frames);
const scaleOf = Math.max(...fx.expect.k);
check("triangle centres match the trainer", maxDiff(frames.centre, fx.expect.centre) < 1e-6, `max diff ${maxDiff(frames.centre, fx.expect.centre).toExponential(1)}`);
check("triangle rotations match the trainer", maxDiff(frames.rot, fx.expect.rot) < 1e-5, `max diff ${maxDiff(frames.rot, fx.expect.rot).toExponential(1)}`);
check("triangle sizes match the trainer", maxDiff(frames.scale, fx.expect.k) < 1e-6 * scaleOf + 1e-9);

const n = fx.tri.length;
const g = { count: n, tri: Uint32Array.from(fx.tri), mean: Float32Array.from(fx.mean), cov: localCovariances(fx.quat, fx.scale, n) };
const means = new Float32Array(n * 3), cov = new Float32Array(n * 6);
placeGaussians(g, frames, means, cov);
const covScale = Math.max(...fx.expect.cov.map(Math.abs));
check("Gaussian means match the trainer", maxDiff(means, fx.expect.means) < 1e-6, `max diff ${maxDiff(means, fx.expect.means).toExponential(1)} m`);
check("Gaussian covariances match the trainer", maxDiff(cov, fx.expect.cov) < 1e-4 * covScale, `max rel diff ${(maxDiff(cov, fx.expect.cov) / covScale).toExponential(1)}`);

if (failures) process.exit(1);
