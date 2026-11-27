// src/format.ts reads what trainer/likeness_splat/export.py writes (fixture from trainer/tests/test_binding.py).
import { readFileSync } from "node:fs";
import { parseAvatar } from "../src/format.js";

let failures = 0;
function check(name: string, ok: boolean, detail = "") {
  console.log(`${ok ? "ok  " : "FAIL"} ${name}${detail ? ` (${detail})` : ""}`);
  if (!ok) failures++;
}
const b = readFileSync("tests/fixtures/tiny.lsplat");
const a = parseAvatar(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
check("header", a.header.count === 3 && a.header.triangleCount === 7 && a.header.parts[0] === "face" && a.header.identity[0] === 0.25);
check("arrays", a.tri[1] === 3 && Math.abs(a.mean[4] - 0.4) < 1e-6 && a.quat[4] === 1 && a.scale[8] === 0.5,
  `tri ${Array.from(a.tri)}, mean[4] ${a.mean[4]}`);
check("quantised colour and opacity", a.color[0] === 255 && a.color[1] === 128 && a.color[2] === 0 && a.opacity[1] === 128 && a.opacity[2] === 255);
check("view-dependent colour and expression correction", !!a.sh1 && a.sh1.length === 27 && Math.abs(a.sh1[0] + 0.05) < 1e-3
  && Math.abs(a.sh1[26] - (26 / 260 - 0.05)) < 1e-3 && a.header.expressionCorrection?.gain[0] === 1.5,
  `sh1[0] ${a.sh1?.[0]}, sh1[26] ${a.sh1?.[26]}`);
check("expression-dependent colour", !!a.dyn && a.dyn.length === 36 && Math.abs(a.dyn[35] - (35 / 700 - 0.02)) < 2e-4
  && a.header.dynamicColor?.map[3][0] === -0.5, `dyn[35] ${a.dyn?.[35]}`);
check("smoothing filter and training camera", !!a.filter3d && Math.abs(a.filter3d[1] - 0.002) < 1e-7 && a.header.camera?.fovY === 12.5);
let threw = false;
try { parseAvatar(new ArrayBuffer(16)); } catch { threw = true; }
check("rejects other files", threw);
if (failures) process.exit(1);
