import { defineConfig, devices } from "@playwright/test";

// Flows run against mock mode by default (no GPU). With DOLI_E2E_REAL=1 they
// run through the dev proxy against a running doli-server (plan M3.0).
const real = process.env.DOLI_E2E_REAL === "1";
const port = 5174; // not 5173, so a developer's dev server can keep running

export default defineConfig({
  testDir: "e2e",
  // The real engine has one generation slot, so turns would queue behind each other.
  fullyParallel: !real,
  workers: real ? 1 : undefined,
  timeout: real ? 300_000 : 30_000,
  reporter: [["list"]],
  use: { baseURL: `http://127.0.0.1:${port}`, trace: "retain-on-failure" },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: {
    command: real ? `npx vite --port ${port} --bypass-lock` : `npx vite --mode mock --port ${port} --bypass-lock`,
    url: `http://127.0.0.1:${port}`,
    reuseExistingServer: false,
    env: { DOLI_MOCK_SPEED: "0.2", PORT: String(port) },
  },
});
