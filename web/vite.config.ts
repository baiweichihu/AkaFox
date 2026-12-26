import fs from "node:fs";
import path from "node:path";
import { defineConfig, type Plugin } from "vite";

const isStaticBuild = process.env.VITE_RUNTIME === "static";

// Default build writes straight into the Python package so `python scripts/run_playground.py`
// serves it without an extra step. Static Pages build (`VITE_RUNTIME=static`) writes a
// self-contained bundle to `dist-pages/` with ORT WASM and Candidate B ONNX model.
const outDir = isStaticBuild
  ? process.env.VITE_OUT_DIR || "dist-pages"
  : "../src/akafox/playground/static";

function copyStaticRuntimeAssets(): Plugin {
  return {
    name: "akafox-copy-static-runtime",
    apply: "build",
    closeBundle() {
      if (!isStaticBuild) return;
      const resolvedOut = path.resolve(__dirname, outDir);

      // 1. Copy single-threaded ORT WASM runtime files (no COOP/COEP headers required)
      const ortSrcDir = path.resolve(__dirname, "node_modules/onnxruntime-web/dist");
      const ortDstDir = path.join(resolvedOut, "ort");
      fs.mkdirSync(ortDstDir, { recursive: true });
      for (const file of ["ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]) {
        const src = path.join(ortSrcDir, file);
        if (fs.existsSync(src)) {
          fs.copyFileSync(src, path.join(ortDstDir, file));
        }
      }

      // 2. Copy Candidate B MapleNet 6L-256 INT8 ONNX model into `models/`
      const modelCandidates = [
        process.env.AKAFOX_PAGES_MODEL,
        path.resolve(__dirname, "../assets/akafox_maplenet_6L_256_int8/akafox_maplenet_6L_256_int8.onnx"),
        path.resolve(
          __dirname,
          "../quantized/release/akafox_maplenet_candB_6L_256_int8/akafox_maplenet_6L_256_int8.onnx",
        ),
      ].filter((p): p is string => Boolean(p));

      const modelSrc = modelCandidates.find((p) => fs.existsSync(p));
      if (modelSrc) {
        const modelDstDir = path.join(resolvedOut, "models");
        fs.mkdirSync(modelDstDir, { recursive: true });
        fs.copyFileSync(modelSrc, path.join(modelDstDir, "akafox_maplenet_6L_256_int8.onnx"));
      } else {
        console.warn(
          "[akafox-copy-static-runtime] Warning: akafox_maplenet_6L_256_int8.onnx not found; set AKAFOX_PAGES_MODEL before deploy.",
        );
      }
    },
  };
}

export default defineConfig({
  base: isStaticBuild ? process.env.VITE_BASE || "./" : "/",
  resolve: {
    alias: isStaticBuild
      ? {}
      : {
          "./local/adapter": path.resolve(__dirname, "src/local/stub.ts"),
        },
  },
  worker: {
    format: "es",
  },
  plugins: [copyStaticRuntimeAssets()],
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
