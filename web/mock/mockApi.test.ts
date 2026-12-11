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
    ["/api/analytics/coactivation", "/api/analytics/coactivation"],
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
    const r = await call("GET", "/api/evals/runs/1");
    expect(r.status).toBe(503);
    check("get", "/api/evals", 503, r.body); // the contract's Unavailable error
  });
});
