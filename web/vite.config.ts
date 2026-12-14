import { defineConfig } from "vite";

// The bundle is written straight into the Python package so that
// `python scripts/run_playground.py` serves it without any extra step.
// `outDir` is resolved relative to this file's directory.
const outDir = "../src/akafox/playground/static";

export default defineConfig({
  base: "/",
  build: {
    outDir,
    emptyOutDir: true,
    target: "es2022",
    assetsInlineLimit: 8192,
    // `assets/` is gitignored repo-wide (training data), so the hashed bundles
    // live under `bundle/` to keep the built UI in version control.
    assetsDir: "bundle",
  },
  server: {
    port: 5173,
    proxy: {
      "/api": { target: "http://127.0.0.1:8000", changeOrigin: true },
      "/ws": { target: "ws://127.0.0.1:8000", ws: true },
    },
  },
});
