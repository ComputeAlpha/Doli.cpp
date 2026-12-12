import { afterEach, describe, expect, it, vi } from "vitest";
import { api, ApiError, buildUrl } from "./client";

afterEach(() => vi.unstubAllGlobals());

describe("api()", () => {
  it("fills path parameters and drops empty query values", () => {
    expect(buildUrl("/api/chats/{id}/messages", { id: 5 }, { a: 1, b: undefined, c: null })).toBe("/api/chats/5/messages?a=1");
  });

  it("sends JSON and parses the answer", async () => {
    const f = vi.fn(async (_u: string, _i: RequestInit) => Response.json({ id: 3 }, { status: 201 }));
    vi.stubGlobal("fetch", f);
    const chat = await api("post", "/api/chats", { body: { title: "x" } });
    expect(chat).toEqual({ id: 3 });
    expect(f.mock.calls[0]?.[1]).toMatchObject({ method: "POST", body: '{"title":"x"}' });
  });

  it("returns undefined on 204", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response(null, { status: 204 })));
    await expect(api("delete", "/api/chats/{id}", { path: { id: 1 } })).resolves.toBeUndefined();
  });

  it("raises the contract error code", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Response.json({ error: { code: "database_unavailable", message: "down" } }, { status: 503 })));
    await expect(api("get", "/api/chats")).rejects.toMatchObject({ status: 503, code: "database_unavailable" });
  });

  it("tolerates a non-JSON error page and a network failure", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("<html>Bad Gateway</html>", { status: 502 })));
    await expect(api("get", "/api/health")).rejects.toMatchObject({ status: 502, code: "http_502" });
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("Failed to fetch"); }));
    const e = await api("get", "/api/health").catch((x: unknown) => x);
    expect(e).toBeInstanceOf(ApiError);
    expect((e as ApiError).code).toBe("network");
  });

  it("says what a body-less 413 means", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => new Response("", { status: 413 })));
    await expect(api("get", "/api/health")).rejects.toMatchObject({ status: 413, code: "http_413", message: expect.stringContaining("64 MiB") });
  });
});
