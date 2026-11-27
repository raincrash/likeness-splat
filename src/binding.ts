// Gaussians bound to the triangles of the ICT face mesh (the GaussianAvatars idea, on ICT-FaceKit
// instead of FLAME). Each Gaussian lives in its parent triangle's local frame, so it follows the
// mesh as likeness's expression weights and head pose deform it.
//
// The definitions here must match trainer/likeness_splat/binding.py exactly:
//
//   triangle (a, b, c) with vertices A, B, C:
//     centre  T = (A + B + C) / 3
//     e0 = normalize(B - A)
//     n  = normalize((B - A) x (C - A))
//     e1 = n x e0
//     R  = [e0 e1 n]           (columns)
//     k  = sqrt(|(B - A) x (C - A)| / 2)   (sqrt of the area: the triangle's size)
//
//   Gaussian with local mean m, local rotation q (unit, w x y z) and local scale s (linear):
//     mean        = T + k R m
//     rotation    = R * rot(q)
//     scale       = k s
//     covariance  = k^2 R (rot(q) diag(s^2) rot(q)^T) R^T

/** Per-triangle frames, recomputed whenever the mesh moves. */
export interface TriangleFrames {
  /** 3 per triangle. */
  centre: Float32Array;
  /** 9 per triangle, column-major [e0 e1 n]. */
  rot: Float32Array;
  /** 1 per triangle. */
  scale: Float32Array;
}

export function allocFrames(nTris: number): TriangleFrames {
  return { centre: new Float32Array(nTris * 3), rot: new Float32Array(nTris * 9), scale: new Float32Array(nTris) };
}

/** Fills `out` with the frames of `tris` (vertex indices, 3 per triangle) over `positions` (xyz per vertex). */
export function triangleFrames(positions: ArrayLike<number>, tris: ArrayLike<number>, out: TriangleFrames): void {
  const n = tris.length / 3;
  const { centre, rot, scale } = out;
  for (let t = 0; t < n; t++) {
    const a = tris[t * 3] * 3, b = tris[t * 3 + 1] * 3, c = tris[t * 3 + 2] * 3;
    const ax = positions[a], ay = positions[a + 1], az = positions[a + 2];
    const ux = positions[b] - ax, uy = positions[b + 1] - ay, uz = positions[b + 2] - az;
    const vx = positions[c] - ax, vy = positions[c + 1] - ay, vz = positions[c + 2] - az;
    centre[t * 3] = ax + (ux + vx) / 3;
    centre[t * 3 + 1] = ay + (uy + vy) / 3;
    centre[t * 3 + 2] = az + (uz + vz) / 3;
    let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    const cross = Math.hypot(nx, ny, nz);
    const ul = Math.hypot(ux, uy, uz) || 1;
    const il = cross || 1;
    nx /= il; ny /= il; nz /= il;
    const e0x = ux / ul, e0y = uy / ul, e0z = uz / ul;
    // e1 = n x e0
    const e1x = ny * e0z - nz * e0y, e1y = nz * e0x - nx * e0z, e1z = nx * e0y - ny * e0x;
    const r = t * 9;
    rot[r] = e0x; rot[r + 1] = e0y; rot[r + 2] = e0z;
    rot[r + 3] = e1x; rot[r + 4] = e1y; rot[r + 5] = e1z;
    rot[r + 6] = nx; rot[r + 7] = ny; rot[r + 8] = nz;
    scale[t] = Math.sqrt(cross / 2);
  }
}

/** Static per-Gaussian data in triangle-local form. */
export interface BoundGaussians {
  count: number;
  /** Index into the bound-triangle list. */
  tri: Uint32Array;
  /** Local mean, 3 per Gaussian. */
  mean: Float32Array;
  /** Local covariance rot(q) diag(s^2) rot(q)^T, upper triangle (xx xy xz yy yz zz), 6 per Gaussian. */
  cov: Float32Array;
}

/** rot(q) diag(s^2) rot(q)^T for unit quaternions (w x y z) and linear scales: 6 per Gaussian. */
export function localCovariances(quat: ArrayLike<number>, scale: ArrayLike<number>, count: number): Float32Array {
  const out = new Float32Array(count * 6);
  for (let i = 0; i < count; i++) {
    let w = quat[i * 4], x = quat[i * 4 + 1], y = quat[i * 4 + 2], z = quat[i * 4 + 3];
    const l = Math.hypot(w, x, y, z) || 1;
    w /= l; x /= l; y /= l; z /= l;
    // Rotation matrix rows.
    const r00 = 1 - 2 * (y * y + z * z), r01 = 2 * (x * y - w * z), r02 = 2 * (x * z + w * y);
    const r10 = 2 * (x * y + w * z), r11 = 1 - 2 * (x * x + z * z), r12 = 2 * (y * z - w * x);
    const r20 = 2 * (x * z - w * y), r21 = 2 * (y * z + w * x), r22 = 1 - 2 * (x * x + y * y);
    const sx = scale[i * 3] ** 2, sy = scale[i * 3 + 1] ** 2, sz = scale[i * 3 + 2] ** 2;
    const o = i * 6;
    out[o] = r00 * r00 * sx + r01 * r01 * sy + r02 * r02 * sz;
    out[o + 1] = r00 * r10 * sx + r01 * r11 * sy + r02 * r12 * sz;
    out[o + 2] = r00 * r20 * sx + r01 * r21 * sy + r02 * r22 * sz;
    out[o + 3] = r10 * r10 * sx + r11 * r11 * sy + r12 * r12 * sz;
    out[o + 4] = r10 * r20 * sx + r11 * r21 * sy + r12 * r22 * sz;
    out[o + 5] = r20 * r20 * sx + r21 * r21 * sy + r22 * r22 * sz;
  }
  return out;
}

/**
 * World (model-space) means and covariances of all Gaussians for the current triangle frames.
 * outMean: 3 per Gaussian; outCov: 6 per Gaussian (xx xy xz yy yz zz).
 */
export function placeGaussians(g: BoundGaussians, f: TriangleFrames, outMean: Float32Array, outCov: Float32Array): void {
  const { tri, mean, cov } = g;
  const { centre, rot, scale } = f;
  for (let i = 0; i < g.count; i++) {
    const t = tri[i], r = t * 9, k = scale[t];
    const mx = mean[i * 3] * k, my = mean[i * 3 + 1] * k, mz = mean[i * 3 + 2] * k;
    const a0 = rot[r], a1 = rot[r + 1], a2 = rot[r + 2]; // e0
    const b0 = rot[r + 3], b1 = rot[r + 4], b2 = rot[r + 5]; // e1
    const c0 = rot[r + 6], c1 = rot[r + 7], c2 = rot[r + 8]; // n
    outMean[i * 3] = centre[t * 3] + a0 * mx + b0 * my + c0 * mz;
    outMean[i * 3 + 1] = centre[t * 3 + 1] + a1 * mx + b1 * my + c1 * mz;
    outMean[i * 3 + 2] = centre[t * 3 + 2] + a2 * mx + b2 * my + c2 * mz;
    // Sigma = k^2 R C R^T with R = [a b c] (columns), C symmetric.
    const o = i * 6;
    const cxx = cov[o], cxy = cov[o + 1], cxz = cov[o + 2], cyy = cov[o + 3], cyz = cov[o + 4], czz = cov[o + 5];
    // P = R C: rows of R are (a0 b0 c0), (a1 b1 c1), (a2 b2 c2).
    const p00 = a0 * cxx + b0 * cxy + c0 * cxz, p01 = a0 * cxy + b0 * cyy + c0 * cyz, p02 = a0 * cxz + b0 * cyz + c0 * czz;
    const p10 = a1 * cxx + b1 * cxy + c1 * cxz, p11 = a1 * cxy + b1 * cyy + c1 * cyz, p12 = a1 * cxz + b1 * cyz + c1 * czz;
    const p20 = a2 * cxx + b2 * cxy + c2 * cxz, p21 = a2 * cxy + b2 * cyy + c2 * cyz, p22 = a2 * cxz + b2 * cyz + c2 * czz;
    const k2 = k * k;
    outCov[o] = k2 * (p00 * a0 + p01 * b0 + p02 * c0);
    outCov[o + 1] = k2 * (p00 * a1 + p01 * b1 + p02 * c1);
    outCov[o + 2] = k2 * (p00 * a2 + p01 * b2 + p02 * c2);
    outCov[o + 3] = k2 * (p10 * a1 + p11 * b1 + p12 * c1);
    outCov[o + 4] = k2 * (p10 * a2 + p11 * b2 + p12 * c2);
    outCov[o + 5] = k2 * (p20 * a2 + p21 * b2 + p22 * c2);
  }
}
