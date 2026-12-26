import { spawnSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";

const dir = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(dir, "..");
const viteBin = path.resolve(webDir, "node_modules", "vite", "bin", "vite.js");

const res = spawnSync(process.execPath, [viteBin, "build"], {
  cwd: webDir,
  stdio: "inherit",
  env: {
    ...process.env,
    VITE_RUNTIME: "static",
  },
});

process.exit(res.status ?? 1);
