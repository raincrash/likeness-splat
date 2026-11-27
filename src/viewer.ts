// The live viewer: likeness tracks a face in any video source (webcam, video file, or a built-in demo
// performer), and a trained Gaussian-splat head follows it.
import "./assets.js";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { IctModel, LikenessAvatar, LikenessTracker, assetUrl, type LikenessFrame } from "likeness";
import { SplatHead } from "./splatAvatar.js";
import { FAITHFUL_DRIVE } from "./tracking.js";
import { observedLandmarks, refineFrame } from "./expressionFit.js";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const msg = (text: string) => ($("msg").textContent = text);
const params = new URLSearchParams(location.search);

// --- scene ---------------------------------------------------------------------------------------

const stage = $("stage");
const renderer = new THREE.WebGLRenderer({ antialias: false, alpha: false, powerPreference: "high-performance" });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.setClearColor(0x0b0d12);
stage.appendChild(renderer.domElement);
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(28, 1, 0.01, 10);
camera.position.set(0, 0, 0.72);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, -0.01, 0);
controls.enableDamping = true;
controls.minDistance = 0.25;
controls.maxDistance = 2;
const mirror = new THREE.Group();
scene.add(mirror);

function resize() {
  const { clientWidth: w, clientHeight: h } = stage;
  if (!w || !h) return;
  renderer.setSize(w, h, false);
  renderer.domElement.style.width = `${w}px`;
  renderer.domElement.style.height = `${h}px`;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(stage);
resize();

/** Frames the head through its training lens: same field of view and distance, looking at the face. */
function frameCamera(h: SplatHead) {
  const { fovY, distance } = h.preferredCamera;
  camera.fov = fovY;
  camera.near = distance * 0.05;
  camera.far = distance * 20;
  camera.position.set(0, 0, distance);
  controls.target.set(0, -0.01, 0);
  controls.minDistance = distance * 0.35;
  controls.maxDistance = distance * 3;
  camera.updateProjectionMatrix();
  controls.update();
}

const mirrorBox = $<HTMLInputElement>("mirror");
const applyMirror = () => {
  mirror.scale.x = mirrorBox.checked ? -1 : 1;
  $("pip").classList.toggle("unmirrored", !mirrorBox.checked);
};
mirrorBox.onchange = applyMirror;
applyMirror();

// --- avatar ------------------------------------------------------------------------------------------

const model = await IctModel.load(assetUrl("ict"));
if (!model) throw new Error("face model not found (run npm run assets)");
let head: SplatHead | null = null;

async function loadAvatar(src: string | ArrayBuffer, label: string) {
  msg(`Loading ${label}…`);
  try {
    const next = await SplatHead.load(src, model!);
    if (head) {
      mirror.remove(head.object);
      head.dispose();
    }
    head = next;
    mirror.add(head.object);
    frameCamera(head);
    msg("");
  } catch (err) {
    msg(`Could not load ${label}: ${(err as Error).message}`);
    throw err;
  }
}
// Default: your own trained avatar at public/avatars/default.lsplat (git-ignored, see docs/training.md), else
// the bundled synthetic sample.
const DEFAULT_AVATARS = ["./avatars/default.lsplat", "./avatars/synthetic.lsplat"];
if (params.get("avatar")) {
  await loadAvatar(params.get("avatar")!, "the avatar").catch(() => undefined);
} else {
  for (const url of DEFAULT_AVATARS) {
    const found = await fetch(url, { method: "HEAD" }).then((r) => r.ok && !(r.headers.get("content-type") ?? "").includes("html"), () => false);
    if (found && (await loadAvatar(url, "the avatar").then(() => true, () => false))) break;
  }
}

$<HTMLInputElement>("avatarFile").onchange = async (e) => {
  const file = (e.target as HTMLInputElement).files?.[0];
  if (file) await loadAvatar(await file.arrayBuffer(), file.name);
};

// --- tracking ------------------------------------------------------------------------------------------

const tracker = await LikenessTracker.create({ hands: false, options: FAITHFUL_DRIVE });
const pose = $<HTMLInputElement>("pose");
let tracked = 0;
let fitMs = 0;
tracker.on("frame", (f: LikenessFrame) => {
  if (!f.face || !head) return;
  tracked++;
  // Refit the mouth and jaw to MediaPipe's 2D landmarks, exactly as at capture (expressionFit.ts), so the
  // avatar is driven with the same kind of weights it was trained on.
  const norm = tracker.lastFaceLandmarks;
  const W = tracker.video.videoWidth, H = tracker.video.videoHeight;
  if (norm && W && H) {
    const t0 = performance.now();
    const { weights } = refineFrame(f.face.head, tracker, observedLandmarks(tracker.landmarks, norm, W, H), W, H);
    fitMs = performance.now() - t0;
    head.applyTracker({ ictWeights: weights, ictNames: tracker.ictNames }, f, pose.checked);
  } else {
    head.applyTracker(tracker, f, pose.checked);
  }
});
tracker.on("error", (e: Error) => console.error(e));

const pip = $<HTMLVideoElement>("pip");
async function track(source: MediaStream | HTMLVideoElement, label: string) {
  msg("");
  stopPerformer();
  if (source instanceof MediaStream) {
    pip.srcObject = source;
    pip.src = "";
    await pip.play().catch(() => undefined);
    await tracker.start(source);
  } else {
    pip.srcObject = null;
    await tracker.start(source);
  }
  console.info(`likeness-splat: tracking ${label} (${tracker.backend} backend)`);
}

$("webcam").onclick = async () => {
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" } });
    await track(stream, "webcam");
  } catch (err) {
    msg(`Camera unavailable: ${(err as Error).message}`);
  }
};

$<HTMLInputElement>("file").onchange = async (e) => {
  const file = (e.target as HTMLInputElement).files?.[0];
  if (!file) return;
  pip.srcObject = null;
  pip.src = URL.createObjectURL(file);
  pip.loop = true;
  await pip.play();
  await track(pip, file.name);
};

// --- demo performer: likeness's built-in head, animated, rendered to a stream and tracked like a camera ---

let performer: LikenessAvatar | null = null;
let performerHost: HTMLDivElement | null = null;
let stopPerformerAnim: (() => void) | null = null;

function stopPerformer() {
  stopPerformerAnim?.();
  stopPerformerAnim = null;
  performer?.dispose();
  performer = null;
  performerHost?.remove();
  performerHost = null;
}

async function startPerformer(): Promise<MediaStream> {
  stopPerformer();
  performerHost = document.createElement("div");
  // Off-screen but laid out, so it renders at a real size.
  performerHost.style.cssText = "position:fixed;left:-10000px;top:0;width:640px;height:480px;";
  document.body.appendChild(performerHost);
  const p = await LikenessAvatar.create({ container: performerHost, mirror: false, orbit: false, hands: false, maxPixelRatio: 1, framing: "head" });
  performer = p;
  const names = p.model.expressionNames;
  const idx = (n: string) => names.indexOf(n);
  const t0 = performance.now();
  const w = new Float32Array(names.length);
  const euler = new THREE.Euler();
  const q = new THREE.Quaternion();
  stopPerformerAnim = p.onRender(() => {
    const t = (performance.now() - t0) / 1000;
    w.fill(0);
    const talk = Math.max(0, Math.sin(t * 2 * Math.PI * 3.2)) * (0.5 + 0.5 * Math.sin(t * 0.7));
    w[idx("jawOpen")] = 0.4 * talk;
    w[idx("mouthLowerDown_L")] = w[idx("mouthLowerDown_R")] = 0.35 * talk;
    const smile = Math.max(0, Math.sin(t * 0.45));
    w[idx("mouthSmile_L")] = w[idx("mouthSmile_R")] = 0.8 * smile;
    w[idx("eyeBlink_L")] = w[idx("eyeBlink_R")] = t % 3.3 < 0.15 ? 1 : 0;
    w[idx("browInnerUp_L")] = w[idx("browInnerUp_R")] = 0.6 * Math.max(0, Math.sin(t * 0.37 + 2));
    p.setExpressionWeights(w);
    euler.set(0.12 * Math.sin(t * 0.43), 0.35 * Math.sin(t * 0.31), 0.05 * Math.sin(t * 0.5), "YXZ");
    p.setHeadRotation(q.setFromEuler(euler));
  });
  return p.renderer.domElement.captureStream(30);
}

$("demo").onclick = async () => {
  const stream = await startPerformer();
  pip.srcObject = stream;
  await pip.play().catch(() => undefined);
  await tracker.start(stream);
};

// --- loop ------------------------------------------------------------------------------------------

const stats = $("stats");
let frames = 0, lastStats = performance.now(), lastTracked = 0;
renderer.setAnimationLoop(() => {
  controls.update();
  head?.update();
  renderer.render(scene, camera);
  frames++;
  const now = performance.now();
  if (now - lastStats > 1000) {
    const dt = (now - lastStats) / 1000;
    stats.textContent = head
      ? `${(head.count / 1000).toFixed(0)}k Gaussians · ${Math.round(frames / dt)} fps · tracked ${Math.round((tracked - lastTracked) / dt)} fps · fit ${fitMs.toFixed(1)} ms · pose ${head.lastUpdateMs.toFixed(1)} ms`
      : "";
    frames = 0;
    lastTracked = tracked;
    lastStats = now;
  }
});

if (params.has("demo")) $("demo").click();
if (!head) msg("No avatar loaded. Train one (see README) or pick an .lsplat file with Avatar….");
Object.assign(window, { tracker, model, get head() { return head; }, renderer, scene, camera });
