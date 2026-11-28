import { defineConfig, type Plugin } from "vite";
import { mkdirSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

/**
 * Dev-only endpoint for synthetic.html: PUT /api/dataset/<name>/<file> writes the request body to
 * data/<name>/<file>. Names are restricted to [A-Za-z0-9._-] so nothing escapes data/.
 */
function datasetWriter(): Plugin {
  const safe = /^[A-Za-z0-9._-]+$/;
  return {
    name: "likeness-splat-dataset",
    configureServer(server) {
      server.middlewares.use("/api/dataset/", (req, res) => {
        const [name, file] = decodeURIComponent((req.url ?? "").replace(/^\//, "")).split("/");
        if (req.method !== "PUT" || !name || !file || !safe.test(name) || !safe.test(file) || file.startsWith(".")) {
          res.statusCode = 400;
          res.end("bad request");
          return;
        }
        const chunks: Buffer[] = [];
        req.on("data", (c: Buffer) => chunks.push(c));
        req.on("end", () => {
          const dir = resolve(__dirname, "data", name);
          mkdirSync(dir, { recursive: true });
          writeFileSync(resolve(dir, file), Buffer.concat(chunks));
          res.end("ok");
        });
      });
    },
  };
}

export default defineConfig({
  base: "./",
  resolve: { dedupe: ["three"] },
  // Captured datasets and training runs are written while the page runs: don't reload on them.
  server: { watch: { ignored: ["**/data/**", "**/runs/**", "**/trainer/**"] } },
  plugins: [datasetWriter()],
  worker: { format: "es" },
  build: {
    target: "es2022",
    rollupOptions: { input: { index: resolve(__dirname, "index.html"), synthetic: resolve(__dirname, "synthetic.html") } },
  },
});
