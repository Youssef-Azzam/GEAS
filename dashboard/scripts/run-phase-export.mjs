import { existsSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";

const here = dirname(fileURLToPath(import.meta.url));
const dashboardRoot = resolve(here, "..");
const repoRoot = resolve(dashboardRoot, "..");
const exporter = join(repoRoot, "scripts", "build_latest_dashboard_payloads.py");

if (process.env.DASHBOARD_SKIP_PHASE_EXPORT === "1") {
  console.log("Skipping phase payload export because DASHBOARD_SKIP_PHASE_EXPORT=1.");
  process.exit(0);
}

const venvPython =
  process.platform === "win32"
    ? join(repoRoot, ".venv", "Scripts", "python.exe")
    : join(repoRoot, ".venv", "bin", "python");

const python = existsSync(venvPython) ? venvPython : "python";
const result = spawnSync(python, [exporter], {
  cwd: dashboardRoot,
  env: process.env,
  stdio: "inherit",
});

process.exit(result.status ?? 1);
