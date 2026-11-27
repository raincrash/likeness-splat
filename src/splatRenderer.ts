// A WebGL2 Gaussian-splat renderer for three.js: one instanced quad per Gaussian, EWA-projected in the
// vertex shader, alpha-blended back to front. Means and covariances come from the CPU each time the
// mesh moves (placeGaussians); the draw order is re-sorted when they or the view change.
//
// The projection matches what the trainer rendered with (metalsplat): pinhole EWA splatting with a
// 0.3 px^2 low-pass and Mip-Splatting's opacity compensation, sRGB colours written as they are.
import * as THREE from "three";

const TEX_WIDTH = 2048;

const vertexShader = /* glsl */ `
precision highp float;
precision highp int;

uniform highp sampler2D uGeom;   // 3 texels per Gaussian: (mean.xyz, cxx), (cxy, cxz, cyy, cyz), (czz, -, -, -)
uniform highp sampler2D uColor;  // 1 texel per Gaussian: sRGB colour, opacity
uniform vec2 uViewport;          // drawing-buffer size in pixels
uniform vec2 uFocal;             // focal lengths in pixels

in vec2 position2;               // quad corner, -1..1
in float aIndex;                 // which Gaussian (draw order)

out vec4 vColor;
out vec2 vPos;                   // offset from the centre, in standard deviations

ivec2 texel(int i) { return ivec2(i % ${TEX_WIDTH}, i / ${TEX_WIDTH}); }

void main() {
  int idx = int(aIndex);
  vec4 g0 = texelFetch(uGeom, texel(idx * 3), 0);
  vec4 g1 = texelFetch(uGeom, texel(idx * 3 + 1), 0);
  vec4 g2 = texelFetch(uGeom, texel(idx * 3 + 2), 0);
  vec4 col = texelFetch(uColor, texel(idx), 0);

  vec4 cam = modelViewMatrix * vec4(g0.xyz, 1.0);
  if (cam.z > -0.01) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; } // behind the camera

  mat3 Sigma = mat3(g0.w, g1.x, g1.y,
                    g1.x, g1.z, g1.w,
                    g1.y, g1.w, g2.x);
  mat3 W = mat3(modelViewMatrix);
  float z = -cam.z;
  // Jacobian of the perspective projection (columns), image y up.
  mat3 J = mat3(uFocal.x / z, 0.0, 0.0,
                0.0, uFocal.y / z, 0.0,
                uFocal.x * cam.x / (z * z), uFocal.y * cam.y / (z * z), 0.0);
  mat3 T = J * W;
  mat3 cov = T * Sigma * transpose(T);
  float a = cov[0][0], b = cov[0][1], c = cov[1][1];
  float det0 = a * c - b * b;
  a += 0.3; c += 0.3;                           // low-pass, as in training
  float det = a * c - b * b;
  if (det <= 0.0) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }
  float opacity = col.a * sqrt(max(det0, 0.0) / det); // Mip-Splatting compensation

  float mid = 0.5 * (a + c);
  float rad = length(vec2(0.5 * (a - c), b));
  float l1 = mid + rad, l2 = max(mid - rad, 0.1);
  vec2 v1 = abs(b) > 1e-8 ? normalize(vec2(b, l1 - a)) : (a >= c ? vec2(1.0, 0.0) : vec2(0.0, 1.0));
  vec2 v2 = vec2(-v1.y, v1.x);
  vec2 offset = position2.x * 3.0 * sqrt(l1) * v1 + position2.y * 3.0 * sqrt(l2) * v2; // pixels, 3 sigma

  vec4 clip = projectionMatrix * cam;
  gl_Position = clip + vec4(offset / uViewport * 2.0 * clip.w, 0.0, 0.0);
  vPos = position2 * 3.0;
  vColor = vec4(col.rgb, opacity);
}
`;

const fragmentShader = /* glsl */ `
precision highp float;
in vec4 vColor;
in vec2 vPos;
out vec4 fragColor;
void main() {
  float power = -0.5 * dot(vPos, vPos);
  float alpha = min(0.99, vColor.a * exp(power));
  if (alpha < 1.0 / 255.0) discard;
  fragColor = vec4(vColor.rgb * alpha, alpha); // premultiplied
}
`;

export class SplatMesh extends THREE.Mesh<THREE.InstancedBufferGeometry, THREE.ShaderMaterial> {
  readonly count: number;
  private geomTex: THREE.DataTexture;
  private geomData: Float32Array;
  private order: Float32Array;
  private orderAttr: THREE.InstancedBufferAttribute;
  private means: Float32Array;
  private depthKeys: Uint32Array;
  private depths: Float32Array;
  private counts = new Uint32Array(65536);
  private sortedFor = new THREE.Matrix4();
  private dirty = true;

  /** colors: sRGB bytes (3 per Gaussian); opacity: bytes. */
  constructor(count: number, colors: Uint8Array, opacity: Uint8Array) {
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.setAttribute("position2", new THREE.BufferAttribute(new Float32Array([-1, -1, 1, -1, 1, 1, -1, 1]), 2));
    geometry.setIndex([0, 1, 2, 0, 2, 3]);
    const order = new Float32Array(count);
    for (let i = 0; i < count; i++) order[i] = i;
    const orderAttr = new THREE.InstancedBufferAttribute(order, 1);
    orderAttr.setUsage(THREE.DynamicDrawUsage);
    geometry.setAttribute("aIndex", orderAttr);
    geometry.instanceCount = count;
    // A dummy position attribute keeps three.js's bounding-sphere code happy.
    geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(12), 3));

    const geomRows = Math.ceil((count * 3) / TEX_WIDTH);
    const geomData = new Float32Array(TEX_WIDTH * geomRows * 4);
    const geomTex = new THREE.DataTexture(geomData, TEX_WIDTH, geomRows, THREE.RGBAFormat, THREE.FloatType);
    geomTex.needsUpdate = true;
    const colRows = Math.ceil(count / TEX_WIDTH);
    const colData = new Float32Array(TEX_WIDTH * colRows * 4);
    for (let i = 0; i < count; i++) {
      colData[i * 4] = colors[i * 3] / 255;
      colData[i * 4 + 1] = colors[i * 3 + 1] / 255;
      colData[i * 4 + 2] = colors[i * 3 + 2] / 255;
      colData[i * 4 + 3] = opacity[i] / 255;
    }
    const colTex = new THREE.DataTexture(colData, TEX_WIDTH, colRows, THREE.RGBAFormat, THREE.FloatType);
    colTex.needsUpdate = true;

    const material = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader,
      fragmentShader,
      uniforms: {
        uGeom: { value: geomTex },
        uColor: { value: colTex },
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
    this.count = count;
    this.geomTex = geomTex;
    this.geomData = geomData;
    this.order = order;
    this.orderAttr = orderAttr;
    this.means = new Float32Array(count * 3);
    this.depthKeys = new Uint32Array(count);
    this.depths = new Float32Array(count);
    this.onBeforeRender = (renderer, _scene, camera) => this.beforeRender(renderer, camera as THREE.PerspectiveCamera);
  }

  /** New means (3 per Gaussian) and covariances (6 per Gaussian: xx xy xz yy yz zz), model space. */
  setGaussians(means: Float32Array, cov: Float32Array): void {
    const d = this.geomData;
    for (let i = 0; i < this.count; i++) {
      const o = i * 12, m = i * 3, c = i * 6;
      d[o] = means[m]; d[o + 1] = means[m + 1]; d[o + 2] = means[m + 2]; d[o + 3] = cov[c];
      d[o + 4] = cov[c + 1]; d[o + 5] = cov[c + 2]; d[o + 6] = cov[c + 3]; d[o + 7] = cov[c + 4];
      d[o + 8] = cov[c + 5];
    }
    this.means.set(means);
    this.geomTex.needsUpdate = true;
    this.dirty = true;
  }

  private beforeRender(renderer: THREE.WebGLRenderer, camera: THREE.PerspectiveCamera): void {
    const size = renderer.getDrawingBufferSize(new THREE.Vector2());
    const u = this.material.uniforms;
    u.uViewport.value.copy(size);
    // projectionMatrix[0][0] = 2f/w (NDC), so f in pixels = P00 * w / 2.
    const p = camera.projectionMatrix.elements;
    u.uFocal.value.set((p[0] * size.x) / 2, (p[5] * size.y) / 2);
    this.modelViewMatrix.multiplyMatrices(camera.matrixWorldInverse, this.matrixWorld);
    if (this.dirty || !this.sortedFor.equals(this.modelViewMatrix)) this.sort(this.modelViewMatrix);
  }

  /** Back-to-front counting sort on view depth (16-bit keys). */
  private sort(mv: THREE.Matrix4): void {
    const e = mv.elements, n = this.count, m = this.means, keys = this.depthKeys;
    // view z = row 2 of the model-view matrix.
    const r0 = e[2], r1 = e[6], r2 = e[10], r3 = e[14];
    const zs = this.depths;
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < n; i++) {
      const z = r0 * m[i * 3] + r1 * m[i * 3 + 1] + r2 * m[i * 3 + 2] + r3;
      zs[i] = z;
      if (z < lo) lo = z;
      if (z > hi) hi = z;
    }
    const scale = hi > lo ? 65535 / (hi - lo) : 0;
    const counts = this.counts;
    counts.fill(0);
    // Most negative z (farthest) first: key = (z - lo) * scale ascending.
    for (let i = 0; i < n; i++) {
      const k = ((zs[i] - lo) * scale) | 0;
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
    this.geomTex.dispose();
    (this.material.uniforms.uColor.value as THREE.Texture).dispose();
  }
}
