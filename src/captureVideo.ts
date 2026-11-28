// Training data from a real video: likeness tracks every frame (expression weights, head pose, the
// face's identity shape), the frame is cropped square around the face and masked to hair and skin
// with MediaPipe's selfie segmenter, and the camera comes from the tracked head pose.
import { FilesetResolver, ImageSegmenter } from "@mediapipe/tasks-vision";
import type { LikenessTracker } from "likeness";
import { putFile, type Dataset, type DatasetFrame } from "./dataset.js";
import { observedLandmarks, refineFrame } from "./expressionFit.js";

const WASM_URL = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm";
const SEGMENTER_URL =
  "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite";
/**
 * selfie_multiclass categories kept in the mask: hair, body skin (neck), face skin, and "others", which is
 * where glasses land. Clothes (4) and the background (0) are dropped.
 */
const KEEP = new Set([1, 2, 3, 5]);
const SIZE = 512;

export interface VideoCaptureOptions {
  dataset: string;
  /** Keep every n-th tracked frame (default 2). */
  every?: number;
  /** Stop after this many frames (default 600). */
  maxFrames?: number;
  onProgress?: (message: string) => void;
  /** Stop early. */
  signal?: AbortSignal;
}

let segmenter: Promise<ImageSegmenter> | null = null;
function getSegmenter(): Promise<ImageSegmenter> {
  segmenter ??= FilesetResolver.forVisionTasks(WASM_URL).then((fs) =>
    ImageSegmenter.createFromOptions(fs, {
      baseOptions: { modelAssetPath: SEGMENTER_URL, delegate: "GPU" },
      runningMode: "IMAGE",
      outputCategoryMask: true,
      outputConfidenceMasks: false,
    }),
  );
  return segmenter;
}

/** Row-major rotation matrix of a unit quaternion (x, y, z, w). */
function quatToMat([x, y, z, w]: readonly number[]): number[] {
  return [
    1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
  ];
}

/**
 * Plays `video` (a file, or a <video> showing a stream) through `tracker` (created with worker: false,
 * so frames are processed synchronously) and writes a dataset. Calibrates on the first ~1.5 s, which
 * should show a relaxed, neutral face.
 */
export async function captureFromVideo(video: HTMLVideoElement, tracker: LikenessTracker, opts: VideoCaptureOptions): Promise<number> {
  const every = opts.every ?? 2;
  const maxFrames = opts.maxFrames ?? 600;
  const say = opts.onProgress ?? (() => undefined);
  const seg = await getSegmenter();
  const crop = document.createElement("canvas");
  crop.width = crop.height = SIZE;
  const ctx = crop.getContext("2d", { willReadFrequently: true })!;
  const frames: DatasetFrame[] = [];
  let identity: number[] | null = null;
  let seen = 0;
  const isFile = !video.srcObject;
  if (isFile) {
    video.loop = false;
    video.currentTime = 0;
    video.playbackRate = 0.5; // process() is synchronous: give it time for every frame
  }
  tracker.calibrate();
  say("Calibrating: hold a relaxed, neutral face…");

  await new Promise<void>((resolve, reject) => {
    const finish = () => resolve();
    video.addEventListener("ended", finish, { once: true });
    opts.signal?.addEventListener("abort", finish, { once: true });
    const step = (_now: number, meta: VideoFrameCallbackMetadata) => {
      if (opts.signal?.aborted || frames.length >= maxFrames) return finish();
      try {
        const t = isFile ? meta.mediaTime * 1000 : performance.now();
        const frame = tracker.process(video, t);
        if (frame?.face && tracker.calibrated) {
          identity ??= Array.from(tracker.fitIdentity() ?? []);
          if (seen++ % every === 0) frames.push(...grab(frame.face.head, tracker, video, frames.length));
          if (frames.length % 10 === 0) say(`${frames.length} frames`);
        }
      } catch (err) {
        reject(err);
        return;
      }
      if (!video.ended) video.requestVideoFrameCallback(step);
    };
    video.requestVideoFrameCallback(step);
    void video.play().catch(reject);
  });
  video.pause();

  // grab() queued the image writes; wait for them, then write the index.
  await Promise.all(pending.splice(0));
  if (!frames.length) throw new Error("no face frames were captured");
  const ds: Dataset = {
    version: 1,
    source: "tracked",
    width: SIZE,
    height: SIZE,
    expressionNames: [...tracker.ictNames],
    identity: identity ?? [],
    frames,
  };
  await putFile(opts.dataset, "frames.json", JSON.stringify(ds));
  say(`Done: ${frames.length} frames in data/${opts.dataset}/.`);
  return frames.length;

  /** Crops, masks and queues one frame; returns its dataset entry (or nothing if the face is off-image). */
  function grab(head: { rotation: number[]; position: number[] }, tr: LikenessTracker, v: HTMLVideoElement, index: number): DatasetFrame[] {
    const lm = tr.lastFaceLandmarks;
    if (!lm) return [];
    const W = v.videoWidth, H = v.videoHeight;
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const p of lm) {
      x0 = Math.min(x0, p.x * W); x1 = Math.max(x1, p.x * W);
      y0 = Math.min(y0, p.y * H); y1 = Math.max(y1, p.y * H);
    }
    // A square about twice the face's height, centred a little above the face (room for hair).
    const side = 2.1 * Math.max(x1 - x0, y1 - y0);
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2 - 0.12 * side;
    const sx = cx - side / 2, sy = cy - side / 2;
    ctx.clearRect(0, 0, SIZE, SIZE);
    ctx.drawImage(v, sx, sy, side, side, 0, 0, SIZE, SIZE);
    const img = ctx.getImageData(0, 0, SIZE, SIZE);
    const res = seg.segment(crop);
    const mask = res.categoryMask!;
    const cat = mask.getAsUint8Array();
    const mw = mask.width, mh = mask.height;
    const keep = new Uint8Array(SIZE * SIZE);
    for (let y = 0; y < SIZE; y++) {
      for (let x = 0; x < SIZE; x++) keep[y * SIZE + x] = KEEP.has(cat[Math.floor((y * mh) / SIZE) * mw + Math.floor((x * mw) / SIZE)]) ? 1 : 0;
    }
    res.close();
    fillHoles(keep, SIZE);
    for (let i = 0; i < SIZE * SIZE; i++) {
      // Outside the video (crop past the edge) stays transparent: alpha is already 0 there.
      if (!keep[i]) img.data[i * 4 + 3] = 0;
    }
    ctx.putImageData(img, 0, 0);
    const file = `${String(index).padStart(6, "0")}.png`;
    pending.push(new Promise<Blob>((ok, fail) => crop.toBlob((b) => (b ? ok(b) : fail(new Error("toBlob failed"))), "image/png"))
      .then((b) => putFile(opts.dataset, file, b)));

    // Camera from the tracked pose, refined by PnP, with the mouth and jaw refit to MediaPipe's 2D
    // landmarks (expressionFit.ts), then cropped.
    const { cam: refined, weights: fitted } = refineFrame(head, tr, observedLandmarks(tr.landmarks, lm, W, H), W, H);
    const s = SIZE / side;
    return [{
      file,
      R_wc: refined.R_wc,
      t_wc: refined.t_wc,
      fx: refined.fx * s,
      fy: refined.fy * s,
      cx: (refined.cx - sx) * s,
      cy: (refined.cy - sy) * s,
      weights: Array.from(fitted, (w) => +w.toFixed(5)),
      split: index % 10 === 9 ? "test" : "train",
    }];
  }
}

const pending: Promise<void>[] = [];

/**
 * Marks as kept every unkept pixel the image border can't reach: holes enclosed by the head (a stray
 * misclassification, a reflection on glasses) would otherwise train see-through spots into the avatar.
 */
export function fillHoles(keep: Uint8Array, size: number): void {
  const outside = new Uint8Array(size * size);
  const stack: number[] = [];
  const push = (i: number) => {
    if (!keep[i] && !outside[i]) {
      outside[i] = 1;
      stack.push(i);
    }
  };
  for (let k = 0; k < size; k++) {
    push(k);
    push((size - 1) * size + k);
    push(k * size);
    push(k * size + size - 1);
  }
  while (stack.length) {
    const i = stack.pop()!;
    const x = i % size, y = (i / size) | 0;
    if (x > 0) push(i - 1);
    if (x < size - 1) push(i + 1);
    if (y > 0) push(i - size);
    if (y < size - 1) push(i + size);
  }
  for (let i = 0; i < size * size; i++) if (!keep[i] && !outside[i]) keep[i] = 1;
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
