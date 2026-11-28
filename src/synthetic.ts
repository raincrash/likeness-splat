// Synthetic training data: likeness's built-in ICT head rendered with random expressions and head
// poses, with exact ground-truth cameras and weights. Validates the trainer and the binding math
// without a camera; real captures (tracked mode) use the same format.
import "./assets.js";
import * as THREE from "three";
import { LikenessAvatar } from "likeness";
import { putFile, type Dataset, type DatasetFrame } from "./dataset.js";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const log = (msg: string) => ($("log").textContent = msg);

const SIZE = 512;
const stage = $("stage");
const avatar = await LikenessAvatar.create({
  container: stage,
  mirror: false,
  orbit: false,
  hands: false,
  background: "transparent",
  maxPixelRatio: 1,
  framing: "head",
});
const names = avatar.model.expressionNames;
(window as unknown as { avatar: LikenessAvatar }).avatar = avatar;

/** Deterministic PRNG (mulberry32), so a seed reproduces a dataset. */
function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Random expression: sparse, mostly symmetric, with talking shapes (jaw, lips) over-represented, and
 * about one frame in eight close to neutral.
 */
function sampleWeights(r: () => number): Float32Array {
  const w = new Float32Array(names.length);
  if (r() < 0.125) return w;
  const p = 0.1;
  names.forEach((n, i) => {
    if (n.endsWith("_R") && names.includes(n.replace(/_R$/, "_L"))) return; // set with its _L partner
    if (r() >= p) return;
    const v = r() ** 1.3;
    w[i] = v;
    if (n.endsWith("_L")) {
      const j = names.indexOf(n.replace(/_L$/, "_R"));
      if (j >= 0) w[j] = r() < 0.75 ? v : r() ** 1.3; // mostly symmetric
    }
  });
  const jaw = names.indexOf("jawOpen");
  if (jaw >= 0 && r() < 0.45) w[jaw] = 0.7 * r();
  for (const [shape, prob] of [["mouthLowerDown", 0.3], ["mouthSmile", 0.25], ["eyeBlink", 0.15]] as const) {
    if (r() >= prob) continue;
    const v = r();
    for (const side of ["_L", "_R"]) {
      const i = names.indexOf(shape + side);
      if (i >= 0) w[i] = v;
    }
  }
  return w;
}

const datasetOf = (frames: DatasetFrame[]): Dataset => ({
  version: 1,
  source: "synthetic",
  width: SIZE,
  height: SIZE,
  expressionNames: [...names],
  identity: new Array(avatar.model.nI).fill(0),
  frames,
});

const nextFrame = () => new Promise<void>((r) => requestAnimationFrame(() => r()));

/** Model -> OpenCV camera extrinsics and intrinsics of the current render. */
function cameraOf(): Pick<DatasetFrame, "R_wc" | "t_wc" | "fx" | "fy" | "cx" | "cy"> {
  const { content } = avatar.internals;
  const cam = avatar.camera;
  avatar.scene.updateMatrixWorld(true);
  cam.updateMatrixWorld(true);
  // model -> world (the head mesh has an identity transform inside `content`) -> three.js view
  // (x right, y up, z backwards); OpenCV flips y and z.
  const mv = new THREE.Matrix4().multiplyMatrices(cam.matrixWorldInverse, content.matrixWorld);
  const e = mv.elements; // column-major
  const R_wc = [e[0], e[4], e[8], -e[1], -e[5], -e[9], -e[2], -e[6], -e[10]];
  const t_wc = [e[12], -e[13], -e[14]];
  const H = avatar.renderer.domElement.height, W = avatar.renderer.domElement.width;
  const fy = H / 2 / Math.tan(THREE.MathUtils.degToRad(cam.fov) / 2);
  return { R_wc, t_wc, fx: fy * cam.zoom, fy: fy * cam.zoom, cx: W / 2, cy: H / 2 };
}

/**
 * Captures `count` frames. The sequence is deterministic in `seed`, so `start` > 0 resumes an
 * interrupted capture: earlier frames are replayed (poses and cameras) without rendering them again.
 * frames.json is rewritten every 25 frames, so a partial dataset is usable too.
 */
async function capture(dataset: string, count: number, seed: number, start = 0): Promise<void> {
  const canvas = avatar.renderer.domElement;
  if (canvas.width !== SIZE || canvas.height !== SIZE) throw new Error(`canvas is ${canvas.width}x${canvas.height}, expected ${SIZE}x${SIZE}`);
  const r = rng(seed);
  const { pivot } = avatar.internals;
  const frames: DatasetFrame[] = [];
  const euler = new THREE.Euler();
  const q = new THREE.Quaternion();
  for (let i = 0; i < count; i++) {
    const weights = sampleWeights(r);
    const deg = Math.PI / 180;
    euler.set((r() * 2 - 1) * 20 * deg, (r() * 2 - 1) * 40 * deg, (r() * 2 - 1) * 10 * deg, "YXZ");
    q.setFromEuler(euler);
    avatar.setExpressionWeights(weights);
    avatar.setHeadRotation(q);
    pivot.quaternion.copy(q); // no easing: this exact pose (rendered synchronously below)
    const cam = cameraOf();
    const file = `${String(i).padStart(6, "0")}.png`;
    if (i >= start) {
      avatar.renderer.render(avatar.scene, avatar.camera);
      const png = await new Promise<Blob>((res, rej) => canvas.toBlob((b) => (b ? res(b) : rej(new Error("toBlob failed"))), "image/png"));
      await putFile(dataset, file, png);
    }
    frames.push({ file, ...cam, weights: Array.from(weights, (v) => +v.toFixed(5)), split: i % 10 === 9 ? "test" : "train" });
    if (i % 10 === 0) log(`${i + 1} / ${count} frames`);
    if (i >= start && (i % 25 === 24 || i === count - 1)) await putFile(dataset, "frames.json", JSON.stringify(datasetOf(frames)));
  }
  log(`Done: ${count} frames in data/${dataset}/ (${frames.filter((f) => f.split === "test").length} held out).`);
}

// A fixed close-up: the head (with a little neck) fills the frame, so the training images resolve skin
// detail. Taking the camera over switches the avatar's auto-framing off.
(avatar as unknown as { userCamera: boolean }).userCamera = true;
avatar.camera.position.set(0, 0, 0.66);
avatar.camera.lookAt(0, -0.005, 0);
await nextFrame();

$("run").onclick = async () => {
  const button = $<HTMLButtonElement>("run");
  button.disabled = true;
  try {
    await capture($<HTMLInputElement>("name").value.trim() || "synthetic", +$<HTMLInputElement>("count").value, +$<HTMLInputElement>("seed").value);
  } catch (err) {
    log(`Failed: ${(err as Error).message}`);
    console.error(err);
  } finally {
    button.disabled = false;
  }
};
(window as unknown as { capture: typeof capture }).capture = capture;
log("Ready.");
