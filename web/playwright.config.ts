import { defineConfig, devices } from "@playwright/test";

// Flows run against mock mode by default (no GPU). With DOLI_E2E_REAL=1 they
// run through the dev proxy against a running doli-server (plan M3.0). With
// DOLI_E2E_BASE=http://127.0.0.1:8420 as well, they run against the app that
// doli-server itself serves (the production build, M3.5), without Vite.
const real = process.env.DOLI_E2E_REAL === "1";
const served = real ? process.env.DOLI_E2E_BASE : undefined;
const port = 5174; // not 5173, so a developer's dev server can keep running

export default defineConfig({
  testDir: "e2e",
  // The real engine has one generation slot, so turns would queue behind each other.
  fullyParallel: !real,
  workers: real ? 1 : undefined,
  timeout: real ? 300_000 : 30_000,
  reporter: [["list"]],
  use: { baseURL: served ?? `http://127.0.0.1:${port}`, trace: "retain-on-failure" },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: served ? undefined : {
    command: real ? `npx vite --port ${port} --bypass-lock` : `npx vite --mode mock --port ${port} --bypass-lock`,
    url: `http://127.0.0.1:${port}`,
    reuseExistingServer: false,
    env: { DOLI_MOCK_SPEED: "0.2", PORT: String(port) },
  },
});
