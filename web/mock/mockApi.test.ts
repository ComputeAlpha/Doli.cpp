// Every answer of the mock API must match the contract, like the real server
// (server/tests/test_api_contract.cpp). Most come straight from the recorded
// fixtures; a few (projects, created chats, the patched chat stream) are made
// here, and this keeps them honest.

// @vitest-environment node

import Ajv2020 from "ajv/dist/2020.js";
import { readFileSync } from "node:fs";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import path from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { parse } from "yaml";
import { readEvents } from "../src/api/sse";
import { createMockHandler } from "./mockApi";

const root = path.resolve(import.meta.dirname, "../../docs/contracts");
type Node = Record<string, unknown>;
const spec = parse(readFileSync(path.join(root, "openapi.yaml"), "utf8")) as Node;

// The same strictness as the server's contract test (server/tests/
// check_api_contract.py, strict()): an object schema that lists properties
// admits no other field unless it says additionalProperties. A component used
// as an allOf base stays open where it is defined; the composite closes with
// unevaluatedProperties, and a plain $ref to the base is wrapped likewise.
const bases = new Set<string>();
(function findBases(n: unknown) {
  if (Array.isArray(n)) return n.forEach(findBases);
  if (!n || typeof n !== "object") return;
  for (const part of ((n as Node).allOf as Node[] | undefined) ?? []) if (typeof part?.$ref === "string") bases.add(part.$ref);
  Object.values(n as Node).forEach(findBases);
})(spec);
const baseNames = new Set([...bases].map((b) => b.split("/").pop()));

function walk(n: unknown, inAllOf = false, topName?: string): unknown {
  if (Array.isArray(n)) return n.map((x) => walk(x));
  if (!n || typeof n !== "object") return n;
  const node = n as Node;
  if (typeof node.$ref === "string" && bases.has(node.$ref) && !inAllOf)
    return { allOf: [walk(node, true)], unevaluatedProperties: false };
  const o: Node = {};
  for (const [k, v] of Object.entries(node)) {
    if (k === "$ref" && typeof v === "string") o[k] = v.replace(/^#\//, "doli#/");
    else if (k.startsWith("x-")) continue;
    else if (k === "allOf") o[k] = (v as unknown[]).map((x) => walk(x, true));
    else o[k] = walk(v);
  }
  const closed = "additionalProperties" in o || "unevaluatedProperties" in o || "allOf" in o;
  if ("properties" in o && !closed && !baseNames.has(topName)) o.additionalProperties = false;
  return o;
}
const prepare = (n: unknown) => walk(n);

const ajv = new Ajv2020({ strict: false, allErrors: true, validateFormats: false });
const comps = spec.components as Node;
ajv.addSchema({
  $id: "doli",
  components: {
    ...(walk(comps) as Node),
    schemas: Object.fromEntries(Object.entries(comps.schemas as Node).map(([k, v]) => [k, walk(v, false, k)])),
  },
});

type Op = { responses: Record<string, { content?: Record<string, { schema?: unknown; "x-sse-events"?: Record<string, unknown> }> }> };
function op(method: string, p: string): Op {
  const o = ((spec.paths as Node)[p] as Node)[method] as Op;
  const responses: Op["responses"] = {};
  for (const [code, r] of Object.entries(o.responses)) {
    const ref = (r as Node).$ref;
    responses[code] = typeof ref === "string" ? ((comps.responses as Node)[ref.split("/").pop()!] as Op["responses"][string]) : r;
  }
  return { responses };
}
function check(method: string, p: string, status: number, body: unknown) {
  const s = op(method, p).responses[String(status)]?.content?.["application/json"]?.schema;
  expect(s, `${method} ${p} ${status} is in the contract`).toBeDefined();
  const v = ajv.compile(prepare(s) as object);
  const ok = v(body);
  expect(ok, `${method.toUpperCase()} ${p} ${status}: ${ajv.errorsText(v.errors)}`).toBe(true);
}

let server: Server;
let base: string;
beforeAll(async () => {
  const h = createMockHandler({ fixturesDir: path.join(root, "fixtures"), referenceDir: path.resolve(root, "../../eval/doli/reference"), speed: 0 });
  server = createServer((req, res) => void h(req, res, () => res.writeHead(404).end()));
  await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
  base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
});
afterAll(() => new Promise<void>((r) => server.close(() => r())));

async function call(method: string, url: string, body?: unknown) {
  const init: RequestInit = { method };
  if (body !== undefined) {
    init.headers = { "Content-Type": "application/json" };
    init.body = JSON.stringify(body);
  }
  const r = await fetch(base + url, init);
  const text = await r.text();
  return { status: r.status, body: text ? (JSON.parse(text) as unknown) : undefined };
}

describe("mock API matches openapi.yaml", () => {
  const gets: [string, string][] = [
    ["/api/health", "/api/health"],
    ["/api/system", "/api/system"],
    ["/api/queue", "/api/queue"],
    ["/api/settings", "/api/settings"],
    ["/api/prompts", "/api/prompts"],
    ["/api/evals", "/api/evals"],
    ["/api/runs", "/api/runs"],
    ["/api/runs/1", "/api/runs/{id}"],
    ["/api/runs/7", "/api/runs/{id}"],
    ["/api/runs?kind=chat&chat_id=2&limit=2&offset=1", "/api/runs"],
    ["/api/chats", "/api/chats"],
    ["/api/chats/1", "/api/chats/{id}"],
    ["/api/chats/1/messages", "/api/chats/{id}/messages"],
    ["/api/chats/2/messages", "/api/chats/{id}/messages"],
    ["/api/projects", "/api/projects"],
    ["/api/projects/1", "/api/projects/{id}"],
    ["/api/projects/1/documents", "/api/projects/{id}/documents"],
    ["/api/documents/1", "/api/documents/{id}"],
    ["/api/documents/5?content=true", "/api/documents/{id}"],
    ["/api/documents/8?content=1", "/api/documents/{id}"],
    ["/api/projects/1/tables", "/api/projects/{id}/tables"],
    ["/api/analytics/experts", "/api/analytics/experts"],
    ["/api/analytics/coactivation?visit=20", "/api/analytics/coactivation"],
    ["/api/analytics/coactivation?layer=3&pass=0&top=10", "/api/analytics/coactivation"],
    ["/api/analytics/coactivation?layer=9&pass=3", "/api/analytics/coactivation"],
    ["/api/analytics/loop", "/api/analytics/loop"],
    ["/api/analytics/throughput", "/api/analytics/throughput"],
  ];
  it.each(gets)("GET %s", async (url, p) => {
    const r = await call("GET", url);
    check("get", p, r.status, r.body);
  });

  it("creates, patches and deletes a chat", async () => {
    const c = await call("POST", "/api/chats", { title: "New", context_mode: "32k" });
    check("post", "/api/chats", 201, c.body);
    const id = (c.body as { id: number }).id;
    const p = await call("PATCH", `/api/chats/${id}`, { title: "Renamed" });
    check("patch", "/api/chats/{id}", 200, p.body);
    expect((await call("DELETE", `/api/chats/${id}`)).status).toBe(204);
    const gone = await call("GET", `/api/chats/${id}`);
    check("get", "/api/chats/{id}", 404, gone.body);
  });

  it("search and cancel", async () => {
    const s = await call("POST", "/api/projects/1/search", { query: "chain wear" });
    check("post", "/api/projects/{id}/search", 200, s.body);
    const c = await call("POST", "/api/generation/cancel", { chat_id: 1 });
    check("post", "/api/generation/cancel", 200, c.body);
  });

  it.each([[1, "ad hoc"], [2, "project"]])("chat %i (%s) streams valid events ending in done", async (chatId) => {
    const r = await fetch(`${base}/api/chats/${chatId}/messages`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content: "hello" }),
    });
    expect(r.status).toBe(200);
    expect(r.headers.get("x-job-id")).toMatch(/^\d+$/);
    const events = op("post", "/api/chats/{id}/messages").responses["200"]!.content!["text/event-stream"]!["x-sse-events"]!;
    const names: string[] = [];
    for await (const e of readEvents(r.body!)) {
      names.push(e.event);
      const v = ajv.compile(prepare(events[e.event]) as object);
      expect(v(e.data), `${e.event}: ${ajv.errorsText(v.errors)}`).toBe(true);
    }
    expect(names.at(-1)).toBe("done");
    expect(names).toContain("token");
  });

  it("stores a sent turn so the history matches the stream", async () => {
    const c = await call("POST", "/api/chats", { project_id: 1 });
    const id = (c.body as { id: number }).id;
    for (const question of ["first question", "second question"]) {
      const r = await fetch(`${base}/api/chats/${id}/messages`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ content: question }) });
      const header = Number(r.headers.get("x-user-message-id"));
      let done: { user_message_id: number } | undefined;
      for await (const e of readEvents(r.body!)) if (e.event === "done") done = e.data as { user_message_id: number };
      expect(done?.user_message_id).toBe(header);
      const m = await call("GET", `/api/chats/${id}/messages`);
      check("get", "/api/chats/{id}/messages", 200, m.body);
      const msgs = (m.body as { messages: { id: number; role: string; content: string; turn_of: number | null }[] }).messages;
      const user = msgs.find((x) => x.id === header);
      expect(user?.content).toBe(question);
      expect(msgs.filter((x) => x.turn_of === header).length).toBeGreaterThan(2);
    }
    const chat = await call("GET", `/api/chats/${id}`);
    expect((chat.body as { title: string }).title).toBe("first question");
  });

  it("projects: create, upload a folder, index, re-index, delete", async () => {
    const created = await call("POST", "/api/projects", { name: "Manuals", description: "test" });
    check("post", "/api/projects", 201, created.body);
    const pid = (created.body as { id: number }).id;
    check("patch", "/api/projects/{id}", 200, (await call("PATCH", `/api/projects/${pid}`, { description: "changed" })).body);

    const form = new FormData();
    form.set("paths", JSON.stringify(["guide/a.md", "guide/deep/b.mdx"]));
    form.append("files", new Blob(["---\ntitle: A\n---\n# A\n\ntext\n\n## Part\n\nmore"]), "a.md");
    form.append("files", new Blob(["# B\n\nbody"]), "b.mdx");
    const up = await fetch(`${base}/api/projects/${pid}/documents`, { method: "POST", body: form });
    const upBody = (await up.json()) as { documents: { id: number; path: string; change: string }[] };
    expect(up.status).toBe(202);
    check("post", "/api/projects/{id}/documents", 202, upBody);
    expect(upBody.documents.map((d) => [d.path, d.change])).toEqual([["guide/a.md", "created"], ["guide/deep/b.mdx", "created"]]);

    await new Promise((r) => setTimeout(r, 20)); // speed 0: the ingest timers fire at once
    const list = await call("GET", `/api/projects/${pid}/documents`);
    check("get", "/api/projects/{id}/documents", 200, list.body);
    expect((list.body as { counts: { ready: number } }).counts.ready).toBe(2);

    const id = upBody.documents[0]!.id;
    const detail = await call("GET", `/api/documents/${id}?content=true`);
    check("get", "/api/documents/{id}", 200, detail.body);
    const d = detail.body as { title: string; chunks: unknown[]; outline: unknown[]; front_matter: Record<string, string> };
    expect(d.title).toBe("A");
    expect(d.front_matter.title).toBe("A");
    expect(d.chunks.length).toBe(2);
    expect(d.outline.length).toBe(2);

    // Same content again is unchanged; a non-Markdown file fails the whole request.
    const again = await call("POST", `/api/projects/${pid}/documents`, { path: "guide/b.md", content: "x" });
    check("post", "/api/projects/{id}/documents", 202, again.body);
    const bad = await call("POST", `/api/projects/${pid}/documents`, { documents: [{ path: "ok.md", content: "x" }, { path: "no.txt", content: "x" }] });
    expect(bad.status).toBe(400);
    check("post", "/api/projects/{id}/documents", 400, bad.body);

    check("post", "/api/documents/{id}/reindex", 202, (await call("POST", `/api/documents/${id}/reindex`, { full: true })).body);
    expect((await call("DELETE", `/api/documents/${id}`)).status).toBe(204);
    expect((await call("DELETE", `/api/projects/${pid}`)).status).toBe(204);
    expect((await call("GET", `/api/projects/${pid}`)).status).toBe(404);
  });

  it("tables: import CSV, preview, conflict, replace, delete", async () => {
    const form = new FormData();
    form.append("file", new Blob(['Part,Price (EUR),Note\nChain,27.5,"11-speed, KMC"\nTube,6,\n']), "Spare parts.csv");
    const r = await fetch(`${base}/api/projects/1/tables`, { method: "POST", body: form });
    const body = (await r.json()) as { tables: { name: string; columns: { type: string }[] }[] };
    expect(r.status).toBe(201);
    check("post", "/api/projects/{id}/tables", 201, body);
    expect(body.tables[0]!.name).toBe("spare_parts");
    expect(body.tables[0]!.columns.map((c) => c.type)).toEqual(["text", "double precision", "text"]);
    const t = await call("GET", "/api/projects/1/tables/spare_parts");
    check("get", "/api/projects/{id}/tables/{name}", 200, t.body);
    expect((t.body as { preview: unknown[][] }).preview[0]).toEqual(["Chain", "27.5", "11-speed, KMC"]);
    const dup = await call("POST", "/api/projects/1/tables", { csv: "a\n1", name: "spare parts" });
    expect(dup.status).toBe(409);
    check("post", "/api/projects/{id}/tables", 409, dup.body);
    check("post", "/api/projects/{id}/tables", 201, (await call("POST", "/api/projects/1/tables", { csv: "a\n1", name: "spare parts", replace: true })).body);
    check("get", "/api/projects/{id}/tables", 200, (await call("GET", "/api/projects/1/tables")).body);
    expect((await call("DELETE", "/api/projects/1/tables/spare_parts")).status).toBe(204);
  });

  it("search with and without the reranker", async () => {
    const a = await call("POST", "/api/projects/1/search", { query: "full service", k: 3 });
    check("post", "/api/projects/{id}/search", 200, a.body);
    expect((a.body as { passages: unknown[] }).passages).toHaveLength(3);
    const b = await call("POST", "/api/projects/1/search", { query: "full service", rerank: false });
    check("post", "/api/projects/{id}/search", 200, b.body);
    expect((b.body as { reranked: boolean }).reranked).toBe(false);
  });

  it("frames come with their headers", async () => {
    const r = await fetch(`${base}/api/runs/1/frames?start=2&count=3`);
    const size = Number(r.headers.get("x-frame-size"));
    expect(Number(r.headers.get("x-frame-count"))).toBe(3);
    expect((await r.arrayBuffer()).byteLength).toBe(3 * size);
  });

  it("an unrecorded route answers 503 unavailable in the contract's error shape", async () => {
    const r = await call("GET", "/api/not-a-route");
    expect(r.status).toBe(503);
    check("get", "/api/evals", 503, r.body); // the contract's Unavailable error
  });

  it("settings: merge, range checks, write-only key, applied jobs", async () => {
    let r = await call("PUT", "/api/settings", { sampler: { temperature: 0.7 }, telemetry: { live_fps: 30 }, web_search: { api_key: "k" } });
    check("put", "/api/settings", 200, r.body);
    const s = r.body as { sampler: { temperature: number; top_p: number }; web_search: { api_key_set: boolean }; applied: unknown[] };
    expect(s.sampler).toMatchObject({ temperature: 0.7, top_p: 1 });
    expect(s.web_search.api_key_set).toBe(true);
    expect(s.applied).toEqual(["live_fps"]);
    r = await call("PUT", "/api/settings", { kv_precision: "q8_0" });
    expect((r.body as { applied: unknown[] }).applied).toEqual([{ restart_job: expect.any(Number) as number }]);
    for (const bad of [{ sampler: { temperature: 9 } }, { sampler: { top_k: 1.5 } }, { nope: 1 }, { web_search: { base_url: "http://x" } }, { reasoning_effort: { adhoc: "huge" } }]) {
      r = await call("PUT", "/api/settings", bad);
      expect(r.status).toBe(400);
      check("put", "/api/settings", 400, r.body);
    }
    r = await call("PUT", "/api/settings", { kv_precision: "auto", sampler: { temperature: 1 }, web_search: { api_key: "" } });
    expect((r.body as { web_search: { api_key_set: boolean } }).web_search.api_key_set).toBe(false);
  });

  it("prompts: create, activate, tools body checked", async () => {
    let r = await call("POST", "/api/prompts", { name: "summary", body: "Summarise.", note: "n" });
    check("post", "/api/prompts", 201, r.body);
    const id = (r.body as { id: number }).id;
    r = await call("POST", `/api/prompts/${id}/activate`);
    check("post", "/api/prompts/{id}/activate", 200, r.body);
    r = await call("GET", "/api/prompts?name=summary");
    check("get", "/api/prompts", 200, r.body);
    expect((r.body as { prompts: { id: number; active: boolean }[] }).prompts.find((p) => p.id === id)?.active).toBe(true);
    r = await call("POST", "/api/prompts", { name: "tools", body: "not json" });
    expect(r.status).toBe(400);
    r = await call("POST", "/api/prompts", { name: "tools", body: JSON.stringify({ rag_search: "Search." }) });
    expect(r.status).toBe(201);
    expect((await call("POST", "/api/prompts/999/activate")).status).toBe(404);
  });

  it("evaluation: run, progress, results, conflict, cancel", async () => {
    let r = await call("POST", "/api/evals/runs", { categories: ["formatting"], configs: [{ kv_precision: "f16" }, { kv_precision: "q8_0" }] });
    check("post", "/api/evals/runs", 202, r.body);
    const id = (r.body as { id: number }).id;
    expect((await call("POST", "/api/evals/runs", {})).status).toBe(409);
    for (let i = 0; i < 100; i++) {
      r = await call("GET", "/api/evals");
      check("get", "/api/evals", 200, r.body);
      if (!(r.body as { status: { running: boolean } }).status.running) break;
      await new Promise((ok) => setTimeout(ok, 5));
    }
    r = await call("GET", `/api/evals/runs/${id}`);
    check("get", "/api/evals/runs/{id}", 200, r.body);
    const { run, results } = r.body as { run: { status: string; summary: { configs: { total: number }[] } }; results: unknown[] };
    expect(run.status).toBe("done");
    expect(run.summary.configs.map((c) => c.total)).toEqual([results.length / 2, results.length / 2]);
    expect((await call("POST", `/api/evals/runs/${id}/cancel`)).status).toBe(409);
    expect((await call("POST", "/api/evals/runs", { configs: [{ kv_precision: "fp8" }] })).status).toBe(400);
  });

  it("system: switch mode and restart", async () => {
    let r = await call("POST", "/api/system/context-mode", { mode: "32k" });
    check("post", "/api/system/context-mode", 200, r.body);
    r = await call("GET", "/api/system");
    check("get", "/api/system", 200, r.body);
    expect((r.body as { context_mode: string }).context_mode).toBe("32k");
    r = await call("POST", "/api/system/engine/restart", { role: "aux" });
    check("post", "/api/system/engine/restart", 200, r.body);
    r = await call("POST", "/api/system/engine/restart", {});
    check("post", "/api/system/engine/restart", 200, r.body);
    await call("POST", "/api/system/context-mode", { mode: "64k" });
  });

  it("runs: replay adds a replay run; cancelled runs refuse; no trace answers no_trace", async () => {
    let r = await call("POST", "/api/runs/1/replay");
    check("post", "/api/runs/{id}/replay", 200, r.body);
    const rr = r.body as { run_id: number; match: boolean };
    expect(rr.match).toBe(true);
    r = await call("GET", "/api/runs/1");
    expect((r.body as { replays: number[] }).replays).toContain(rr.run_id);
    r = await call("GET", `/api/runs/${rr.run_id}`);
    check("get", "/api/runs/{id}", 200, r.body);
    expect(r.body).toMatchObject({ kind: "replay", replay_of: 1 });
    r = await call("POST", "/api/runs/7/replay");
    expect(r.status).toBe(409);
    check("post", "/api/runs/{id}/replay", 409, r.body);
    r = await call("GET", "/api/runs/7/frames");
    expect(r.status).toBe(404);
    expect((r.body as { error: { code: string } }).error.code).toBe("no_trace");
  });

  it("frames cover the whole run with consecutive positions", async () => {
    const r = await fetch(`${base}/api/runs/1/frames?start=120&count=200`);
    expect(r.headers.get("x-frame-total")).toBe("236");
    const n = Number(r.headers.get("x-frame-count"));
    expect(n).toBe(116);
    const dv = new DataView(await r.arrayBuffer());
    for (let i = 1; i < n; i++) expect(Number(dv.getBigInt64(i * 2000 + 8, true)) - Number(dv.getBigInt64((i - 1) * 2000 + 8, true))).toBe(1);
  });

  it("coactivation answers for the visit asked for", async () => {
    const a = await call("GET", "/api/analytics/coactivation?layer=9&pass=3");
    expect(a.body).toMatchObject({ visit: 33, layer: 9, pass: 3 }) // 6 + 2 × 12 + 3;
    const b = await call("GET", "/api/analytics/coactivation?visit=20");
    expect((a.body as { pairs: number[][] }).pairs[0]).not.toEqual((b.body as { pairs: number[][] }).pairs[0]);
    expect((await call("GET", "/api/analytics/coactivation?layer=9")).status).toBe(400);
    expect((await call("GET", "/api/analytics/coactivation?layer=2&pass=1")).status).toBe(400);
  });
});

describe("mock API serving Qwen4 (doli_mock_model cookie) matches openapi.yaml", () => {
  const Q4 = { Cookie: "doli_mock_model=qwen4-35b-a3b" };
  async function q4(method: string, url: string, body?: unknown) {
    const init: RequestInit = { method, headers: { ...Q4, ...(body !== undefined ? { "Content-Type": "application/json" } : {}) } };
    if (body !== undefined) init.body = JSON.stringify(body);
    const r = await fetch(base + url, init);
    const text = await r.text();
    return { status: r.status, headers: r.headers, body: text ? (JSON.parse(text) as unknown) : undefined };
  }
  const gets: [string, string][] = [
    ["/api/health", "/api/health"],
    ["/api/system", "/api/system"],
    ["/api/settings", "/api/settings"],
    ["/api/prompts", "/api/prompts"],
    ["/api/runs", "/api/runs"],
    ["/api/runs/1", "/api/runs/{id}"],
    ["/api/runs/2", "/api/runs/{id}"],
    ["/api/chats/1/messages", "/api/chats/{id}/messages"],
    ["/api/analytics/experts", "/api/analytics/experts"],
    ["/api/analytics/loop", "/api/analytics/loop"],
    ["/api/analytics/throughput", "/api/analytics/throughput"],
    ["/api/analytics/coactivation?layer=33&pass=0&top=10", "/api/analytics/coactivation"],
  ];
  it.each(gets)("GET %s", async (url, p) => {
    const r = await q4("GET", url);
    check("get", p, r.status, r.body);
  });

  it("describes the served model, and the other profile keeps Inkling's", async () => {
    const s = (await q4("GET", "/api/system")).body as Record<string, any>;
    expect(s.model).toMatchObject({ id: "qwen4-35b-a3b", loop: false, kv_precisions: ["auto"], default_mode: "256k" });
    expect(s.model.modes.map((m: { name: string }) => m.name)).toEqual(["64k", "256k", "1m"]);
    expect(s.model.vscode_entry).toMatchObject({ id: "qwen4-35b-a3b", contextWindow: 1048576 });
    expect(s.llm.drafter_stats).toMatchObject({ pays: true });
    expect(s.llm.session_cache).toBeDefined();
    const ink = (await call("GET", "/api/system")).body as Record<string, any>;
    expect(ink.model).toMatchObject({ id: "inkling-2-mini", loop: true });
    expect(ink.llm.drafter_stats).toBeUndefined();
  });

  it("settings take Qwen4's values only", async () => {
    let r = await q4("GET", "/api/settings");
    expect(r.body).toMatchObject({ context_mode: "256k", max_tokens: 16384, sampler: { top_k: 20, top_p: 0.95 }, vision: { max_image_tokens: 2116 } });
    for (const bad of [{ kv_precision: "q8_0" }, { context_mode: "128k" }, { reasoning_effort: { adhoc: "medium" } }, { reasoning_effort: { adhoc: 0.5 } }, { vision: { max_image_tokens: 2117 } }]) {
      r = await q4("PUT", "/api/settings", bad);
      expect(r.status, JSON.stringify(bad)).toBe(400);
    }
    r = await q4("PUT", "/api/settings", { reasoning_effort: { think_harder: "high" } });
    check("put", "/api/settings", 200, r.body);
    await q4("PUT", "/api/settings", { reasoning_effort: { think_harder: "xhigh" } });
  });

  it("analytics have Qwen4's shapes", async () => {
    const e = (await q4("GET", "/api/analytics/experts")).body as { visits: number; experts: number; classes: Record<string, number[]> };
    expect([e.visits, e.experts, e.classes.all!.length]).toEqual([40, 256, 40 * 256]);
    const l = (await q4("GET", "/api/analytics/loop")).body as Record<string, any>;
    expect(l.frame_version).toBe(2);
    expect(l.tiers.cold_per_visit).toHaveLength(40);
    expect(l.qsa).toMatchObject({ layers: 10, heads: 16 });
    expect(l.qsa.select).toHaveLength(40);
    expect(l.qsa.attn_entropy).toHaveLength(160);
    const t = (await q4("GET", "/api/analytics/throughput")).body as { ms_per_token: Record<string, number> };
    expect(Object.keys(t.ms_per_token)).toContain("stage1");
    expect((await q4("GET", "/api/analytics/coactivation?layer=9&pass=3")).status).toBe(400);
  });

  it("Qwen4 runs carry version 2 frames; modes and prompts follow the profile", async () => {
    const runs = ((await q4("GET", "/api/runs")).body as { runs: { id: number; model_id: string }[] }).runs;
    expect(runs.find((r) => r.id === 1)!.model_id).toBe("qwen4-35b-a3b");
    expect(runs.find((r) => r.id === 2)!.model_id).toBe("inkling-2-mini");
    const r = await fetch(`${base}/api/runs/1/frames?start=10&count=20`, { headers: Q4 });
    expect(r.headers.get("x-frame-version")).toBe("2");
    const dv = new DataView(await r.arrayBuffer());
    expect(dv.getUint16(4, true)).toBe(2);
    expect(dv.byteLength).toBe(20 * 2000);
    let m = await q4("POST", "/api/system/context-mode", { mode: "128k" });
    expect(m.status).toBe(400);
    m = await q4("POST", "/api/system/context-mode", { mode: "1m" });
    check("post", "/api/system/context-mode", 200, m.body);
    await q4("POST", "/api/system/context-mode", { mode: "256k" });
    const p = await q4("POST", "/api/prompts", { name: "persona", body: "Qwen persona", profile: "qwen4-35b-a3b" });
    check("post", "/api/prompts", 201, p.body);
    expect(p.body).toMatchObject({ profile: "qwen4-35b-a3b" });
  });
});
