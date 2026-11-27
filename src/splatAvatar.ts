// A trained Gaussian-splat head, posed by ICT expression weights and a head rotation.
//
//   const avatar = await SplatHead.load("avatars/synthetic.lsplat", ictModel);
//   scene.add(avatar.object);
//   tracker.on("frame", (f) => avatar.applyTracker(tracker, f));
import * as THREE from "three";
import type { IctModel, LikenessFrame } from "likeness";
import { allocFrames, localCovariances, placeGaussians, triangleFrames, type BoundGaussians, type TriangleFrames } from "./binding.js";
import { boundTriangles, parseAvatar, type SplatAvatar } from "./format.js";
import { SplatMesh } from "./splatRenderer.js";

/** What a tracker exposes for driving (LikenessTracker implements it). */
export interface WeightSource {
  readonly ictWeights: Float32Array;
  readonly ictNames: readonly string[];
}

export class SplatHead {
  /** Add this to the scene. Its rotation follows the head; it pivots about the face. */
  readonly object = new THREE.Group();
  readonly mesh: SplatMesh;
  readonly data: SplatAvatar;
  /** Milliseconds spent posing the Gaussians on the CPU in the last update. */
  lastUpdateMs = 0;

  private readonly pivot = new THREE.Group();
  private readonly tris: Uint32Array;
  private readonly frames: TriangleFrames;
  private readonly gaussians: BoundGaussians;
  private readonly positions: Float32Array;
  private readonly means: Float32Array;
  private readonly cov: Float32Array;
  private readonly weights: Float32Array;
  private readonly targetQuat = new THREE.Quaternion();
  private nameMap: { source: readonly string[]; index: Int16Array } | null = null;

  private constructor(data: SplatAvatar, private readonly model: IctModel) {
    this.data = data;
    const h = data.header;
    if (h.expressionNames.length !== model.nE || h.expressionNames.some((n, i) => n !== model.expressionNames[i])) {
      throw new Error("this avatar was trained with a different ICT face model (expression list differs)");
    }
    model.setIdentity(h.identity);
    this.tris = boundTriangles(data, model.tris, model.meta.parts);
    this.frames = allocFrames(h.triangleCount);
    this.gaussians = { count: h.count, tri: data.tri, mean: data.mean, cov: localCovariances(data.quat, data.scale, h.count) };
    this.positions = new Float32Array(model.nV * 3);
    this.means = new Float32Array(h.count * 3);
    this.cov = new Float32Array(h.count * 6);
    this.weights = new Float32Array(model.nE);
    this.mesh = new SplatMesh(h.count, data.color, data.opacity);

    // Pivot about the face (like likeness's built-in head), not the neck.
    const box = new THREE.Box3().setFromArray(model.base);
    const centre = box.getCenter(new THREE.Vector3());
    centre.y += (box.max.y - box.min.y) * 0.1;
    this.mesh.position.copy(centre).negate();
    this.pivot.add(this.mesh);
    this.object.add(this.pivot);
    this.setWeights(this.weights);
  }

  static async load(url: string | ArrayBuffer, model: IctModel): Promise<SplatHead> {
    let buf: ArrayBuffer;
    if (typeof url === "string") {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`loading ${url}: ${res.status}`);
      buf = await res.arrayBuffer();
    } else {
      buf = url;
    }
    return new SplatHead(parseAvatar(buf), model);
  }

  get count(): number {
    return this.data.header.count;
  }

  /** Poses the Gaussians for ICT expression weights (model.expressionNames order). */
  setWeights(weights: ArrayLike<number>): void {
    const t0 = performance.now();
    this.model.evaluate(weights, this.positions);
    triangleFrames(this.positions, this.tris, this.frames);
    placeGaussians(this.gaussians, this.frames, this.means, this.cov);
    this.mesh.setGaussians(this.means, this.cov);
    this.lastUpdateMs = performance.now() - t0;
  }

  /** Head rotation (camera-frame quaternion, as in LikenessFrame); eased towards per frame by update(). */
  setHeadRotation(x: number, y: number, z: number, w: number): void {
    const len = Math.hypot(x, y, z, w);
    if (len > 1e-6 && Number.isFinite(len)) this.targetQuat.set(x / len, y / len, z / len, w / len);
  }

  /** Applies a tracker's latest weights and a frame's head pose. */
  applyTracker(source: WeightSource, frame: LikenessFrame, headPose = true): void {
    if (!frame.face) return;
    const map = this.mapFor(source.ictNames);
    const w = source.ictWeights;
    for (let i = 0; i < this.weights.length; i++) this.weights[i] = map[i] >= 0 ? w[map[i]] : 0;
    this.setWeights(this.weights);
    if (headPose) this.setHeadRotation(...frame.face.head.rotation);
    else this.setHeadRotation(0, 0, 0, 1);
  }

  /** Call once per rendered frame. */
  update(): void {
    this.pivot.quaternion.slerp(this.targetQuat, 0.5);
  }

  dispose(): void {
    this.mesh.dispose();
  }

  private mapFor(names: readonly string[]): Int16Array {
    if (this.nameMap?.source !== names) {
      const own = this.model.expressionNames;
      this.nameMap = { source: names, index: Int16Array.from(own, (n) => names.indexOf(n)) };
    }
    return this.nameMap.index;
  }
}
