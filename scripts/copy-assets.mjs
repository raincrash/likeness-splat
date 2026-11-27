// Copies likeness's runtime data files (face model, hand models, MediaPipe worker) into public/likeness,
// where likeness looks for them when bundled (its default asset base is "/likeness/").
import { cpSync, existsSync, mkdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const pkg = dirname(require.resolve("likeness/package.json"));
const src = resolve(pkg, "dist/lib/assets");
if (!existsSync(src)) {
  console.error(`likeness assets not found at ${src}; build likeness first (npm run build:lib in likeness).`);
  process.exit(1);
}
const dest = resolve("public/likeness");
mkdirSync(dest, { recursive: true });
cpSync(src, dest, { recursive: true });
console.log(`likeness assets -> ${dest}`);
