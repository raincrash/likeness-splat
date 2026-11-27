// A WebGL2 Gaussian-splat renderer for three.js: one instanced quad per Gaussian, alpha-blended back to
// front. Gaussians are posed on the GPU: each frame only the bound triangles' frames are uploaded (from
// triangleFrames), and the vertex shader places every Gaussian in its triangle (src/binding.ts maths),
// so the per-frame CPU cost depends on the mesh, not the number of Gaussians.
//
// The projection matches the trainer (metalsplat): pinhole EWA splatting with a 0.3 px^2 low-pass and
// Mip-Splatting's opacity compensation; sRGB colours (plus degree-1 view dependence) written as they are.
import * as THREE from "three";
import type { TriangleFrames } from "./binding.js";

const TEX_WIDTH = 2048;

const vertexShader = /* glsl */ `
precision highp float;
precision highp int;

uniform highp sampler2D uStatic;  // 3 texels per Gaussian: (tri, mean.xyz), (cxx cxy cxz cyy), (cyz czz opacity filter)
uniform highp sampler2D uColor;   // 1 texel per Gaussian: sRGB colour
uniform highp sampler2D uSH;      // 3 texels per Gaussian: rows of the view-dependent term (for d.x, d.y, d.z)
uniform highp sampler2D uFrames;  // 4 texels per triangle: (centre, k), (e0), (e1), (n)
uniform highp sampler2D uDyn;     // 4 texels per Gaussian: expression-dependent colour directions (RGB)
uniform bool uHasSH;
uniform bool uHasDyn;
uniform vec4 uDynZ;               // expression coefficients for uDyn, from the current weights
uniform vec3 uCamPos;             // camera position in model space
uniform vec2 uViewport;
uniform vec2 uFocal;

in vec2 position2;
in float aIndex;

out vec4 vColor;
out vec2 vPos;

ivec2 texel(int i) { return ivec2(i % ${TEX_WIDTH}, i / ${TEX_WIDTH}); }

void main() {
  int idx = int(aIndex);
  vec4 s0 = texelFetch(uStatic, texel(idx * 3), 0);
  vec4 s1 = texelFetch(uStatic, texel(idx * 3 + 1), 0);
  vec4 s2 = texelFetch(uStatic, texel(idx * 3 + 2), 0);
  int tri = int(s0.x);
  vec4 f0 = texelFetch(uFrames, texel(tri * 4), 0);
  vec3 e0 = texelFetch(uFrames, texel(tri * 4 + 1), 0).xyz;
  vec3 e1 = texelFetch(uFrames, texel(tri * 4 + 2), 0).xyz;
  vec3 nrm = texelFetch(uFrames, texel(tri * 4 + 3), 0).xyz;
  float k = f0.w;
  mat3 R = mat3(e0, e1, nrm);                       // columns
  vec3 mean = f0.xyz + k * (R * s0.yzw);
  mat3 C = mat3(s1.x, s1.y, s1.z,
                s1.y, s1.w, s2.x,
                s1.z, s2.x, s2.y);
  mat3 Sigma = (k * k) * (R * C * transpose(R));
  float opacity3d = s2.z;
  if (s2.w > 0.0) {
    // Mip-Splatting 3D filter: no detail finer than the training cameras resolved.
    float det0 = determinant(Sigma);
    Sigma += mat3(s2.w * s2.w);
    opacity3d *= sqrt(max(det0, 0.0) / max(determinant(Sigma), 1e-30));
  }

  vec4 cam = modelViewMatrix * vec4(mean, 1.0);
  if (cam.z > -0.01) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }
  mat3 W = mat3(modelViewMatrix);
  float z = -cam.z;
  mat3 J = mat3(uFocal.x / z, 0.0, 0.0,
                0.0, uFocal.y / z, 0.0,
                uFocal.x * cam.x / (z * z), uFocal.y * cam.y / (z * z), 0.0);
  mat3 T = J * W;
  mat3 cov = T * Sigma * transpose(T);
  float a = cov[0][0], b = cov[0][1], c = cov[1][1];
  float det0 = a * c - b * b;
  a += 0.3; c += 0.3;
  float det = a * c - b * b;
  if (det <= 0.0) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }
  float opacity = opacity3d * sqrt(max(det0, 0.0) / det);

  float mid = 0.5 * (a + c);
  float rad = length(vec2(0.5 * (a - c), b));
  float l1 = mid + rad, l2 = max(mid - rad, 0.1);
  vec2 v1 = abs(b) > 1e-8 ? normalize(vec2(b, l1 - a)) : (a >= c ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
  vec2 v2 = vec2(-v1.y, v1.x);
  vec2 offset = position2.x * 3.0 * sqrt(l1) * v1 + position2.y * 3.0 * sqrt(l2) * v2;

  vec3 rgb = texelFetch(uColor, texel(idx), 0).rgb;
  if (uHasSH) {
    vec3 d = normalize(mean - uCamPos);
    rgb += d.x * texelFetch(uSH, texel(idx * 3), 0).rgb
         + d.y * texelFetch(uSH, texel(idx * 3 + 1), 0).rgb
         + d.z * texelFetch(uSH, texel(idx * 3 + 2), 0).rgb;
  }
  if (uHasDyn) {
    rgb += uDynZ.x * texelFetch(uDyn, texel(idx * 4), 0).rgb
         + uDynZ.y * texelFetch(uDyn, texel(idx * 4 + 1), 0).rgb
         + uDynZ.z * texelFetch(uDyn, texel(idx * 4 + 2), 0).rgb
         + uDynZ.w * texelFetch(uDyn, texel(idx * 4 + 3), 0).rgb;
  }
  rgb = clamp(rgb, 0.0, 1.0);

  vec4 clip = projectionMatrix * cam;
  gl_Position = clip + vec4(offset / uViewport * 2.0 * clip.w, 0.0, 0.0);
  vPos = position2 * 3.0;
  vColor = vec4(rgb, opacity);
}
`;

const fragmentShader = /* glsl */ `
precision highp float;
in vec4 vColor;
in vec2 vPos;
out vec4 fragColor;
void main() {
  float alpha = min(0.99, vColor.a * exp(-0.5 * dot(vPos, vPos)));
  if (alpha < 1.0 / 255.0) discard;
  fragColor = vec4(vColor.rgb * alpha, alpha); // premultiplied
}
`;

/** Static Gaussian data, triangle-local (see binding.ts). */
export interface SplatData {
  count: number;
  tri: Uint32Array;
  /** Local mean, 3 per Gaussian. */
  mean: Float32Array;
  /** Local covariance, 6 per Gaussian (localCovariances). */
  cov: Float32Array;
  /** sRGB bytes, 3 per Gaussian. */
  color: Uint8Array;
  opacity: Uint8Array;
  /** View-dependent colour, 9 per Gaussian, or null. */
  sh1: Float32Array | null;
  /** Mip-Splatting 3D smoothing radius per Gaussian (metres), or null. */
  filter3d?: Float32Array | null;
  /** Expression-dependent colour directions, 4 x RGB per Gaussian, or null. */
  dyn?: Float32Array | null;
}

function floatTexture(texels: number): { tex: THREE.DataTexture; data: Float32Array } {
  const rows = Math.max(1, Math.ceil(texels / TEX_WIDTH));
  const data = new Float32Array(TEX_WIDTH * rows * 4);
  const tex = new THREE.DataTexture(data, TEX_WIDTH, rows, THREE.RGBAFormat, THREE.FloatType);
  tex.needsUpdate = true;
  return { tex, data };
}

export class SplatMesh extends THREE.Mesh<THREE.InstancedBufferGeometry, THREE.ShaderMaterial> {
  readonly count: number;
  private readonly g: SplatData;
  private readonly framesTex: THREE.DataTexture;
  private readonly framesData: Float32Array;
  private frames: TriangleFrames | null = null;
  private readonly order: Float32Array;
  private readonly orderAttr: THREE.InstancedBufferAttribute;
  private readonly keys: Uint32Array;
  private readonly depths: Float32Array;
  private readonly counts = new Uint32Array(65536);
  private triDepth: Float32Array;
  private readonly sortedFor = new THREE.Matrix4();
  private readonly camPos = new THREE.Vector3();
  private readonly inv = new THREE.Matrix4();
  private dirty = true;

  constructor(g: SplatData, triangleCount: number) {
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.setAttribute("position2", new THREE.BufferAttribute(new Float32Array([-1, -1, 1, -1, 1, 1, -1, 1]), 2));
    geometry.setIndex([0, 1, 2, 0, 2, 3]);
    geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(12), 3));
    const n = g.count;
    const order = new Float32Array(n);
    for (let i = 0; i < n; i++) order[i] = i;
    const orderAttr = new THREE.InstancedBufferAttribute(order, 1);
    orderAttr.setUsage(THREE.DynamicDrawUsage);
    geometry.setAttribute("aIndex", orderAttr);
    geometry.instanceCount = n;

    const st = floatTexture(n * 3);
    const col = floatTexture(n);
    const sh = floatTexture(g.sh1 ? n * 3 : 1);
    const dyn = floatTexture(g.dyn ? n * 4 : 1);
    if (g.dyn) {
      const rank = g.dyn.length / (n * 3);
      if (rank !== 4) throw new Error(`expression-dependent colour of rank ${rank} is not supported (expected 4)`);
      for (let i = 0; i < n * 4; i++) {
        dyn.data[i * 4] = g.dyn[i * 3]; dyn.data[i * 4 + 1] = g.dyn[i * 3 + 1]; dyn.data[i * 4 + 2] = g.dyn[i * 3 + 2];
      }
    }
    for (let i = 0; i < n; i++) {
      const o = i * 12, m = i * 3, c = i * 6;
      st.data[o] = g.tri[i];
      st.data[o + 1] = g.mean[m]; st.data[o + 2] = g.mean[m + 1]; st.data[o + 3] = g.mean[m + 2];
      st.data[o + 4] = g.cov[c]; st.data[o + 5] = g.cov[c + 1]; st.data[o + 6] = g.cov[c + 2]; st.data[o + 7] = g.cov[c + 3];
      st.data[o + 8] = g.cov[c + 4]; st.data[o + 9] = g.cov[c + 5]; st.data[o + 10] = g.opacity[i] / 255;
      st.data[o + 11] = g.filter3d ? g.filter3d[i] : 0;
      col.data[i * 4] = g.color[m] / 255; col.data[i * 4 + 1] = g.color[m + 1] / 255; col.data[i * 4 + 2] = g.color[m + 2] / 255;
      if (g.sh1) for (let k = 0; k < 3; k++) for (let ch = 0; ch < 3; ch++) sh.data[(i * 3 + k) * 4 + ch] = g.sh1[i * 9 + k * 3 + ch];
    }
    const fr = floatTexture(triangleCount * 4);

    const material = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader,
      fragmentShader,
      uniforms: {
        uStatic: { value: st.tex },
        uColor: { value: col.tex },
        uSH: { value: sh.tex },
        uFrames: { value: fr.tex },
        uDyn: { value: dyn.tex },
        uHasSH: { value: !!g.sh1 },
        uHasDyn: { value: !!g.dyn },
        uDynZ: { value: new THREE.Vector4() },
        uCamPos: { value: new THREE.Vector3() },
        uViewport: { value: new THREE.Vector2(1, 1) },
        uFocal: { value: new THREE.Vector2(1, 1) },
      },
      transparent: true,
      // Splats have no facing; a mirrored parent (negative scale) would otherwise cull every quad.
      side: THREE.DoubleSide,
      depthTest: false,
      depthWrite: false,
      blending: THREE.CustomBlending,
      blendSrc: THREE.OneFactor,
      blendDst: THREE.OneMinusSrcAlphaFactor,
      blendSrcAlpha: THREE.OneFactor,
      blendDstAlpha: THREE.OneMinusSrcAlphaFactor,
    });
    super(geometry, material);
    this.frustumCulled = false;
    this.count = n;
    this.g = g;
    this.framesTex = fr.tex;
    this.framesData = fr.data;
    this.order = order;
    this.orderAttr = orderAttr;
    this.keys = new Uint32Array(n);
    this.depths = new Float32Array(n);
    this.triDepth = new Float32Array(triangleCount * 4);
    this.onBeforeRender = (renderer, _scene, camera) => this.beforeRender(renderer, camera as THREE.PerspectiveCamera);
  }

  /** Expression coefficients of the expression-dependent colour (z = map · weights). */
  setDynamicZ(z: ArrayLike<number>): void {
    (this.material.uniforms.uDynZ.value as THREE.Vector4).set(z[0] ?? 0, z[1] ?? 0, z[2] ?? 0, z[3] ?? 0);
  }

  /** Uploads the triangle frames of the current mesh pose (triangleFrames output). */
  setFrames(frames: TriangleFrames): void {
    const d = this.framesData, { centre, rot, scale } = frames;
    const nT = scale.length;
    for (let t = 0; t < nT; t++) {
      const o = t * 16, r = t * 9;
      d[o] = centre[t * 3]; d[o + 1] = centre[t * 3 + 1]; d[o + 2] = centre[t * 3 + 2]; d[o + 3] = scale[t];
      d[o + 4] = rot[r]; d[o + 5] = rot[r + 1]; d[o + 6] = rot[r + 2];
      d[o + 8] = rot[r + 3]; d[o + 9] = rot[r + 4]; d[o + 10] = rot[r + 5];
      d[o + 12] = rot[r + 6]; d[o + 13] = rot[r + 7]; d[o + 14] = rot[r + 8];
    }
    this.framesTex.needsUpdate = true;
    this.frames = frames;
    this.dirty = true;
  }

  private beforeRender(renderer: THREE.WebGLRenderer, camera: THREE.PerspectiveCamera): void {
    const size = renderer.getDrawingBufferSize(new THREE.Vector2());
    const u = this.material.uniforms;
    u.uViewport.value.copy(size);
    const p = camera.projectionMatrix.elements;
    u.uFocal.value.set((p[0] * size.x) / 2, (p[5] * size.y) / 2);
    this.modelViewMatrix.multiplyMatrices(camera.matrixWorldInverse, this.matrixWorld);
    // Camera position in model space, for the view-dependent colour.
    this.inv.copy(this.matrixWorld).invert();
    u.uCamPos.value.copy(this.camPos.setFromMatrixPosition(camera.matrixWorld).applyMatrix4(this.inv));
    if (this.frames && (this.dirty || !this.sortedFor.equals(this.modelViewMatrix))) this.sort(this.modelViewMatrix, this.frames);
  }

  /**
   * Back-to-front counting sort on view depth (16-bit keys). Depths come from the triangle frames:
   * per triangle, depth(m) = dc + a0 m.x + a1 m.y + a2 m.z, so the Gaussians never need placing on the CPU.
   */
  private sort(mv: THREE.Matrix4, f: TriangleFrames): void {
    const e = mv.elements;
    const r0 = e[2], r1 = e[6], r2 = e[10], r3 = e[14]; // view z row
    const { centre, rot, scale } = f;
    const nT = scale.length, td = this.triDepth;
    for (let t = 0; t < nT; t++) {
      const r = t * 9, k = scale[t];
      td[t * 4] = r0 * centre[t * 3] + r1 * centre[t * 3 + 1] + r2 * centre[t * 3 + 2] + r3;
      td[t * 4 + 1] = k * (r0 * rot[r] + r1 * rot[r + 1] + r2 * rot[r + 2]);
      td[t * 4 + 2] = k * (r0 * rot[r + 3] + r1 * rot[r + 4] + r2 * rot[r + 5]);
      td[t * 4 + 3] = k * (r0 * rot[r + 6] + r1 * rot[r + 7] + r2 * rot[r + 8]);
    }
    const n = this.count, { tri, mean } = this.g, zs = this.depths, keys = this.keys;
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < n; i++) {
      const t = tri[i] * 4;
      const z = td[t] + td[t + 1] * mean[i * 3] + td[t + 2] * mean[i * 3 + 1] + td[t + 3] * mean[i * 3 + 2];
      zs[i] = z;
      if (z < lo) lo = z;
      if (z > hi) hi = z;
    }
    const s = hi > lo ? 65535 / (hi - lo) : 0;
    const counts = this.counts;
    counts.fill(0);
    for (let i = 0; i < n; i++) {
      const k = ((zs[i] - lo) * s) | 0; // farthest (most negative z) first
      keys[i] = k;
      counts[k]++;
    }
    for (let k = 1; k < 65536; k++) counts[k] += counts[k - 1];
    const order = this.order;
    for (let i = n - 1; i >= 0; i--) order[--counts[keys[i]]] = i;
    this.orderAttr.needsUpdate = true;
    this.sortedFor.copy(mv);
    this.dirty = false;
  }

  dispose(): void {
    this.geometry.dispose();
    this.material.dispose();
    for (const name of ["uStatic", "uColor", "uSH", "uFrames", "uDyn"]) (this.material.uniforms[name].value as THREE.Texture).dispose();
  }
}
