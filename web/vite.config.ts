/// <reference types="vitest/config" />
import react from "@vitejs/plugin-react";
import path from "node:path";
import { defineConfig } from "vite";
import { mockApi } from "./mock/mockApi.ts";

// `vite` proxies /api to doli-server (127.0.0.1:8420, or DOLI_SERVER).
// `vite --mode mock` answers /api from the recorded fixtures instead
// (DOLI_MOCK_MODEL=qwen4-35b-a3b serves the Qwen4 profile).
export default defineConfig(({ mode }) => {
  const mock = mode === "mock";
  const target = process.env.DOLI_SERVER ?? "http://127.0.0.1:8420";
  return {
    plugins: [
      react(),
      ...(mock
        ? [mockApi({
            fixturesDir: path.resolve(import.meta.dirname, "../docs/contracts/fixtures"),
            referenceDir: path.resolve(import.meta.dirname, "../eval/doli/reference"),
            speed: Number(process.env.DOLI_MOCK_SPEED ?? 1),
            // inkling-2-mini (default) or qwen4-35b-a3b; a `doli_mock_model` cookie overrides it per browser.
            model: process.env.DOLI_MOCK_MODEL })]
        : []),
    ],
    server: {
      host: "127.0.0.1",
      port: Number(process.env.PORT ?? 5173),
      strictPort: true,
      fs: { allow: [".."] },
      proxy: mock
        ? undefined
        : {
            // SSE passes through unbuffered; closing the browser stream closes
            // the upstream one, which cancels the turn (sse.md).
            "/api": { target, changeOrigin: false, ws: false },
          },
    },
    preview: { host: "127.0.0.1", port: 4173, strictPort: true },
    build: { outDir: "dist", sourcemap: true, target: "es2022" },
    test: {
      environment: "jsdom",
      setupFiles: ["./src/test/setup.ts"],
      include: ["src/**/*.test.{ts,tsx}", "mock/**/*.test.ts"],
      css: false,
    },
  };
});
