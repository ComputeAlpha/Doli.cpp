import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, within } from "@testing-library/react";
import { readFileSync } from "node:fs";
import path from "node:path";
import { createMemoryRouter, RouterProvider } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { routes } from "../App";

const fixtures = path.resolve(import.meta.dirname, "../../../docs/contracts/fixtures/rest");
const health = JSON.parse(readFileSync(path.join(fixtures, "health.json"), "utf8")) as Record<string, unknown>;

class FakeEventSource {
  static CLOSED = 2;
  readyState = 1;
  onopen: (() => void) | null = null;
  onerror: (() => void) | null = null;
  constructor(readonly url: string) {}
  addEventListener() {}
  close() {}
}

function renderAt(url: string) {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const router = createMemoryRouter(routes, { initialEntries: [url] });
  return render(
    <QueryClientProvider client={qc}>
      <RouterProvider router={router} />
    </QueryClientProvider>,
  );
}

/** Answers /api/health with `h`, and the chat screen's lists with empty ones. */
function serve(h: unknown) {
  return vi.fn(async (url: string) => {
    if (url.startsWith("/api/health")) return Response.json(h);
    if (url.startsWith("/api/projects")) return Response.json({ projects: [] });
    if (url.startsWith("/api/chats")) return Response.json({ chats: [], total: 0 });
    return Response.json({ error: { code: "not_found", message: url } }, { status: 404 });
  });
}

beforeEach(() => vi.stubGlobal("EventSource", FakeEventSource));
afterEach(() => vi.unstubAllGlobals());

describe("Shell", () => {
  it("shows engine and database state from /api/health", async () => {
    vi.stubGlobal("fetch", serve(health));
    renderAt("/chat");
    const dock = screen.getByLabelText("System status");
    expect(await within(dock).findAllByText("ready")).toHaveLength(2);
    expect(within(dock).getByText("ok")).toBeInTheDocument();
    expect(within(dock).getByText("64k")).toBeInTheDocument();
    expect(await screen.findByRole("heading", { name: "Chat" })).toBeInTheDocument();
  });

  it("shows a degraded banner when the database is down", async () => {
    const degraded = { ...health, status: "degraded", database: { ok: false, latency_ms: null, schema_version: null, error: "down" } };
    vi.stubGlobal("fetch", serve(degraded));
    renderAt("/system");
    expect(await screen.findByText(/Degraded: database unavailable/)).toBeInTheDocument();
  });

  it("shows when the server cannot be reached", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("Failed to fetch"); }));
    renderAt("/");
    expect(await screen.findByRole("alert")).toHaveTextContent("cannot be reached");
  });
});
