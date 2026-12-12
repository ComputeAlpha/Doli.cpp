# Doli web app (Phase 3)

The web app for `doli-server` (React, TypeScript, Vite; spec section 9). It is built against the frozen contracts in `../docs/contracts/`. Start with [`frontend.md`](../docs/contracts/frontend.md).

## Run

    npm ci
    npm run dev:mock     # http://127.0.0.1:5173, /api answered from the recorded fixtures (no GPU)
    npm run dev          # http://127.0.0.1:5173, /api proxied to doli-server on 127.0.0.1:8420 (DOLI_SERVER to change)

`DOLI_MOCK_SPEED=0.2 npm run dev:mock` replays the streams five times faster.

## Check

    npm run check        # regenerate types from openapi.yaml, tsc, Vitest (CTest: contract_web_client)
    npm run e2e          # Playwright flows against mock mode (on port 5174)
    npm run e2e:server   # the same flows against a running doli-server
    npm run build        # static build in dist/ (served by doli-server from M3.5)

The first Playwright run needs `npx playwright install --only-shell chromium`.

## Layout

| Path | What |
|---|---|
| `src/api/schema.d.ts` | Generated from `openapi.yaml` by `npm run gen:api`. Do not edit. |
| `src/api/client.ts` | Typed `api(method, path, opts)` and `ApiError` (branch on `code`) |
| `src/api/sse.ts` | SSE parser and `sendMessage()` for the POST chat stream |
| `src/api/queries.ts` | TanStack Query client and the shared hooks |
| `src/stores/live.ts` | The one shared `/api/live` connection (Zustand) |
| `src/theme/` | Spec 9.2 tokens, the RGB motion classes and reduced-motion handling |
| `src/components/`, `src/pages/` | The shell and the screens; `/design` shows the design system |
| `mock/mockApi.ts` | Mock mode: a Vite middleware that serves `docs/contracts/fixtures`. Its test checks every answer against the contract. |
| `e2e/` | Playwright flows |
