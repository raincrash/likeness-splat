// Training data from an image sequence (e.g. a research dataset's frames): likeness tracks each image,
// the camera comes from the tracked head pose refined by PnP, and the mask is the image's alpha
// channel (sequences with the background already removed) or MediaPipe's selfie segmenter otherwise.
import type { LikenessTracker } from "likeness";
import { cameraFromHead } from "./captureVideo.js";
import { putFile, type Dataset, type DatasetFrame } from "./dataset.js";
import { posedLandmarks, refinePose } from "./pnp.js";

export interface SequenceFrame {
  name: string;
  load(): Promise<ImageBitmap>;
}

export interface ImageCaptureOptions {
  dataset: string;
  /** Principal point in pixels, if known (default: the image centre). */
  principal?: [number, number];
  /** Frames from the start used for neutral calibration (default 45; they should show a relaxed face). */
  calibrationFrames?: number;
  /** Keep every n-th frame (default 1). */
  every?: number;
  /**
   * Use the source images in place instead of writing copies: returns each frame's path relative to
   * data/<dataset>/. Only for 512x512 images whose alpha channel is already the mask.
   */
  reference?: (frame: SequenceFrame) => string;
  onProgress?: (message: string) => void;
  signal?: AbortSignal;
}

/**
 * Tracks square, face-centred images (the dataset keeps them whole, resized to 512 if needed) with a
 * tracker created with `worker: false` and the sequence's true field of view (`hfov`).
 */
export async function captureFromImages(frames: SequenceFrame[], tracker: LikenessTracker, opts: ImageCaptureOptions): Promise<number> {
  const say = opts.onProgress ?? (() => undefined);
  const first = await frames[0].load();
  const W = first.width, H = first.height;
  first.close();
  if (W !== H) throw new Error(`expected square images, got ${W}x${H}`);
  const OUT = 512;

  // The tracker reads a <video>; a canvas with the same fields works for MediaPipe and likeness.
  const view = document.createElement("canvas");
  view.width = W;
  view.height = H;
  const vctx = view.getContext("2d")!;
  Object.defineProperties(view, { readyState: { value: 4 }, videoWidth: { value: W }, videoHeight: { value: H } });
  const asVideo = view as unknown as HTMLVideoElement;
  const out = document.createElement("canvas");
  out.width = out.height = OUT;
  const octx = out.getContext("2d")!;

  let t = 0;
  const show = (img: ImageBitmap) => {
    vctx.fillStyle = "#808080"; // a neutral backdrop behind cut-out frames
    vctx.fillRect(0, 0, W, H);
    vctx.drawImage(img, 0, 0);
  };

  // Pass 1: calibrate on the opening frames, then fit the face's identity shape.
  tracker.calibrate();
  const nCal = Math.min(opts.calibrationFrames ?? 45, frames.length);
  for (let k = 0; !tracker.calibrated && k < nCal * 3; k++) {
    const img = await frames[k % nCal].load();
    show(img);
    img.close();
    tracker.process(asVideo, (t += 33));
  }
  if (!tracker.calibrated) throw new Error("calibration failed: no face found in the opening frames");
  const identity = Array.from(tracker.fitIdentity() ?? []);
  say("Calibrated; tracking…");

  // Pass 2: track every frame (twice, so the filters settle on it) and write it.
  const lm = tracker.landmarks;
  const result: DatasetFrame[] = [];
  const writes: Promise<void>[] = [];
  const every = opts.every ?? 1;
  for (let i = 0; i < frames.length; i += every) {
    if (opts.signal?.aborted) break;
    const img = await frames[i].load();
    show(img);
    let frame = null;
    for (let r = 0; r < 2; r++) frame = tracker.process(asVideo, (t += 33));
    const norm = tracker.lastFaceLandmarks;
    if (!frame?.face || !norm) {
      img.close();
      continue;
    }
    const cam = cameraFromHead(frame.face.head, tracker.focalPx, W, H, { x: 0, y: 0, size: 1, out: 1 });
    if (opts.principal) [cam.cx, cam.cy] = opts.principal;
    const observed = new Float32Array(lm.count * 2);
    lm.mpIndex.forEach((mp, k) => {
      observed[k * 2] = norm[mp].x * W;
      observed[k * 2 + 1] = norm[mp].y * H;
    });
    const refined = refinePose(cam, posedLandmarks(lm, tracker.ictNames, tracker.ictWeights), observed);
    const s = OUT / W;

    let file: string;
    if (opts.reference) {
      if (W !== OUT) throw new Error(`reference needs ${OUT}x${OUT} images, got ${W}x${H}`);
      file = opts.reference(frames[i]);
      img.close();
    } else {
      octx.clearRect(0, 0, OUT, OUT);
      octx.drawImage(img, 0, 0, OUT, OUT); // keeps the image's alpha: the mask
      img.close();
      file = `${String(result.length).padStart(6, "0")}.png`;
      const blob = await new Promise<Blob>((ok, fail) => out.toBlob((b) => (b ? ok(b) : fail(new Error("toBlob failed"))), "image/png"));
      writes.push(putFile(opts.dataset, file, blob));
    }
    result.push({
      file,
      R_wc: refined.R_wc,
      t_wc: refined.t_wc,
      fx: refined.fx * s,
      fy: refined.fy * s,
      cx: refined.cx * s,
      cy: refined.cy * s,
      weights: Array.from(tracker.ictWeights, (w) => +w.toFixed(5)),
      split: result.length % 10 === 9 ? "test" : "train",
    });
    if (result.length % 50 === 0) say(`${result.length} frames`);
  }
  await Promise.all(writes);
  const ds: Dataset = {
    version: 1,
    source: "tracked",
    width: OUT,
    height: OUT,
    expressionNames: [...tracker.ictNames],
    identity,
    frames: result,
  };
  await putFile(opts.dataset, "frames.json", JSON.stringify(ds));
  say(`Done: ${result.length} frames in data/${opts.dataset}/.`);
  return result.length;
}
