// Mock projects, documents, tables and search (plan M3.2). Seeded from the
// recorded fixtures and the reference corpus they were built from; uploads
// go through pending → indexing → ready on timers, like the background
// ingest of doli-server, so progress UIs can be exercised.

import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import type { IncomingMessage, ServerResponse } from "node:http";
import path from "node:path";
import { parseMultipart, readRaw } from "./multipart.ts";

type Json = Record<string, unknown>;
type Handler = (req: IncomingMessage, res: ServerResponse, m: RegExpMatchArray, url: URL) => void | Promise<void>;
export type Route = [string, RegExp, Handler];

export interface LibraryCtx {
  rest: (name: string) => Json;
  referenceDir: string | undefined;
  speed: number;
  chats: Json[];
  busyChat: (id: number) => boolean;
  send: (res: ServerResponse, status: number, body?: unknown) => void;
  error: (res: ServerResponse, status: number, code: string, message: string) => void;
}

const MAX_FILES = 500;
const MAX_FILE_BYTES = 4 << 20;
const MAX_BODY = 64 << 20; // doli_server.cpp setClientMaxBodySize

const now = () => new Date().toISOString();

/** Chunks for a document without recorded ones: one per heading section, long sections split. */
export function synthChunks(docId: number, content: string): Json[] {
  const lines = content.split("\n");
  let start = 1;
  if (lines[0] === "---") {
    const end = lines.indexOf("---", 1);
    if (end > 0) start = end + 2;
  }
  const chunks: Json[] = [];
  const stack: string[] = [];
  let cur: { from: number; heading: string[] } | null = null;
  const close = (to: number) => {
    if (!cur) return;
    const body = lines.slice(cur.from - 1, to);
    if (body.join("").trim()) {
      for (let a = cur.from; a <= to; a += 40) {
        const b = Math.min(to, a + 39);
        const text = lines.slice(a - 1, b).join("\n");
        chunks.push({
          id: docId * 1000 + chunks.length,
          ordinal: chunks.length,
          heading_path: [...cur.heading],
          line_start: a,
          line_end: b,
          token_count: Math.max(1, Math.ceil(text.length / 4)),
        });
      }
    }
    cur = null;
  };
  for (let i = start; i <= lines.length; i++) {
    const h = /^(#{1,6})\s+(.*)$/.exec(lines[i - 1] ?? "");
    if (h && h[1]!.length <= 3) {
      close(i - 1);
      stack.length = h[1]!.length - 1;
      stack[h[1]!.length - 1] = h[2]!.trim();
      cur = { from: i, heading: stack.filter(Boolean) };
    } else if (!cur && (lines[i - 1] ?? "").trim()) {
      cur = { from: i, heading: stack.filter(Boolean) };
    }
  }
  close(lines.length);
  return chunks;
}

function outlineOf(content: string): Json[] {
  const lines = content.split("\n");
  const heads: { line: number; level: number; title: string }[] = [];
  lines.forEach((l, i) => {
    const h = /^(#{1,6})\s+(.*)$/.exec(l);
    if (h) heads.push({ line: i + 1, level: h[1]!.length, title: h[2]!.trim() });
  });
  return heads.map((h, i) => {
    const next = heads.slice(i + 1).find((x) => x.level <= h.level);
    return { ...h, section_end: next ? next.line - 1 : lines.length };
  });
}

function frontMatter(content: string): Json {
  const lines = content.split("\n");
  if (lines[0] !== "---") return {};
  const end = lines.indexOf("---", 1);
  const out: Json = {};
  for (const l of lines.slice(1, end > 0 ? end : 1)) {
    const m = /^([\w-]+):\s*(.*)$/.exec(l);
    if (m) out[m[1]!] = m[2]!.replace(/^["']|["']$/g, "");
  }
  return out;
}

function titleOf(p: string, content: string): string {
  const fm = frontMatter(content);
  if (typeof fm.title === "string" && fm.title) return fm.title;
  const h = /^#\s+(.*)$/m.exec(content);
  return h?.[1]?.trim() ?? path.basename(p).replace(/\.(md|mdx|markdown)$/, "");
}

function cleanPath(p: string): string {
  const parts = p.replace(/\\/g, "/").split("/").filter((x) => x && x !== ".");
  if (parts.some((x) => x === "..")) return "";
  return parts.join("/");
}

function kindOf(p: string): "md" | "mdx" | null {
  if (/\.(md|markdown)$/i.test(p)) return "md";
  if (/\.mdx$/i.test(p)) return "mdx";
  return null;
}

export function createLibrary(ctx: LibraryCtx) {
  const { rest, send, error } = ctx;
  const recordedDoc = rest("document.json");
  const seededDocs = rest("documents.json").documents as Json[];
  const workshopId = (seededDocs[0]?.project_id as number | undefined) ?? 1;

  const projects: Json[] = [
    {
      id: workshopId, name: "Workshop", description: "Built from eval/doli/reference (mock fixtures)", settings: {}, eval: false,
      created_at: (seededDocs[0]?.created_at as string) ?? now(), updated_at: (seededDocs[0]?.updated_at as string) ?? now(),
    },
  ];
  let nextProjectId = workshopId + 1;
  const docs: Json[] = seededDocs.map((d) => ({ ...d }));
  let nextDocId = Math.max(0, ...docs.map((d) => d.id as number)) + 1;
  const contents = new Map<number, string>();
  const tableRows = new Map<number, (string | null)[][]>();
  const recordedTable = rest("table.json");
  const tables: Json[] = (rest("tables.json").tables as Json[]).map((t) => ({ ...t }));
  for (const t of tables) if (t.id === recordedTable.id) tableRows.set(t.id as number, recordedTable.preview as (string | null)[][]);
  let nextTableId = Math.max(0, ...tables.map((t) => t.id as number)) + 1;

  function contentOf(d: Json): string {
    const id = d.id as number;
    if (!contents.has(id)) {
      let c = "";
      if (id === recordedDoc.id) c = String(recordedDoc.content ?? "");
      else
        try {
          c = ctx.referenceDir ? readFileSync(path.join(ctx.referenceDir, d.path as string), "utf8") : "";
        } catch {
          /* not available */
        }
      contents.set(id, c);
    }
    return contents.get(id)!;
  }

  function projectJson(p: Json): Json {
    const id = p.id as number;
    return {
      ...p,
      chat_count: ctx.chats.filter((c) => c.project_id === id).length,
      document_count: docs.filter((d) => d.project_id === id).length,
      table_count: tables.filter((t) => t.project_id === id).length,
    };
  }
  const findProject = (id: string | number) => projects.find((p) => p.id === Number(id));
  const touch = (pid: number) => {
    const p = findProject(pid);
    if (p) p.updated_at = now();
  };

  function documentDetail(d: Json, withContent: boolean): Json {
    const content = contentOf(d);
    const recorded = d.id === recordedDoc.id;
    const out: Json = {
      ...d,
      front_matter: recorded ? recordedDoc.front_matter : frontMatter(content),
      outline: recorded ? recordedDoc.outline : outlineOf(content),
      index_params: d.status === "ready" ? (recordedDoc.index_params ?? null) : null,
      chunks: d.status !== "ready" ? [] : recorded ? recordedDoc.chunks : synthChunks(d.id as number, content),
    };
    if (withContent) out.content = content;
    return out;
  }

  /** pending → indexing → ready, as the ingest workers do. */
  function ingest(d: Json) {
    d.status = "pending";
    d.error = null;
    setTimeout(() => {
      if (!docs.includes(d)) return;
      d.status = "indexing";
      d.updated_at = now();
      setTimeout(() => {
        if (!docs.includes(d)) return;
        const content = contentOf(d);
        const chunks = synthChunks(d.id as number, content);
        Object.assign(d, {
          status: "ready",
          chunk_count: chunks.length,
          token_count: chunks.reduce((n, c) => n + (c.token_count as number), 0),
          indexed_at: now(),
          updated_at: now(),
        });
        // Markdown tables would become project tables here; the mock skips that.
      }, 1500 * ctx.speed);
    }, 500 * ctx.speed + Math.random() * 400 * ctx.speed);
  }

  function addDocument(pid: number, p: string, content: string): Json {
    const existing = docs.find((d) => d.project_id === pid && d.path === p);
    const hash = createHash("sha256").update(content).digest("hex");
    const lines = content.split("\n").length;
    if (existing) {
      if (existing.content_hash === hash && existing.status !== "error") return { id: existing.id, path: p, status: existing.status, change: "unchanged" };
      contents.set(existing.id as number, content);
      Object.assign(existing, { title: titleOf(p, content), bytes: Buffer.byteLength(content), line_count: lines, content_hash: hash, updated_at: now() });
      ingest(existing);
      return { id: existing.id, path: p, status: "pending", change: "updated" };
    }
    const d: Json = {
      id: nextDocId++, project_id: pid, path: p, title: titleOf(p, content), kind: kindOf(p), status: "pending", error: null,
      bytes: Buffer.byteLength(content), line_count: lines, token_count: 0, chunk_count: 0, content_hash: hash,
      created_at: now(), updated_at: now(), indexed_at: null,
    };
    contents.set(d.id as number, content);
    docs.push(d);
    ingest(d);
    return { id: d.id, path: p, status: "pending", change: "created" };
  }

  async function body(req: IncomingMessage): Promise<{ raw: Buffer; type: string }> {
    return { raw: await readRaw(req), type: req.headers["content-type"] ?? "" };
  }

  function csvRows(text: string): string[][] {
    const rows: string[][] = [];
    let row: string[] = [];
    let cell = "";
    let q = false;
    for (let i = 0; i < text.length; i++) {
      const ch = text[i]!;
      if (q) {
        if (ch === '"' && text[i + 1] === '"') { cell += '"'; i++; }
        else if (ch === '"') q = false;
        else cell += ch;
      } else if (ch === '"') q = true;
      else if (ch === ",") { row.push(cell); cell = ""; }
      else if (ch === "\n" || ch === "\r") {
        if (ch === "\r" && text[i + 1] === "\n") i++;
        row.push(cell); cell = "";
        if (row.some((c) => c !== "")) rows.push(row);
        row = [];
      } else cell += ch;
    }
    row.push(cell);
    if (row.some((c) => c !== "")) rows.push(row);
    return rows;
  }
  const sqlName = (s: string) => s.toLowerCase().replace(/\.[^.]+$/, "").replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "").replace(/^(\d)/, "t_$1") || "table";

  function importCsv(pid: number, csv: string, fileName: string, name: string | undefined, replace: boolean): Json | { error: [number, string, string] } {
    const rows = csvRows(csv);
    if (rows.length < 1 || !rows[0]!.length) return { error: [400, "bad_csv", `${fileName}: no header row`] };
    const tname = sqlName(name || fileName);
    const existing = tables.find((t) => t.project_id === pid && t.name === tname);
    if (existing && !replace) return { error: [409, "conflict", `a table named ${tname} exists; replace it or choose another name`] };
    const header = rows[0]!;
    const data = rows.slice(1);
    const numeric = (j: number) => data.length > 0 && data.every((r) => r[j] === undefined || r[j] === "" || /^-?\d+(\.\d+)?$/.test(r[j]!));
    const columns = header.map((h, j) => ({ name: sqlName(h) || `col${j + 1}`, type: numeric(j) ? (data.every((r) => !r[j]?.includes(".")) ? "bigint" : "double precision") : "text", source_name: h }));
    const t: Json = { id: existing?.id ?? nextTableId++, project_id: pid, name: tname, source: "csv", source_name: fileName, document_id: null, row_count: data.length, columns };
    if (existing) tables.splice(tables.indexOf(existing), 1, t);
    else tables.push(t);
    tableRows.set(t.id as number, data.slice(0, 20).map((r) => header.map((_, j) => (r[j] === undefined || r[j] === "" ? null : r[j]!))));
    return t;
  }

  const routes: Route[] = [
    ["GET", /^\/api\/projects$/, (_q, res) => {
      const list = [...projects].sort((a, b) => String(b.updated_at).localeCompare(String(a.updated_at)));
      send(res, 200, { projects: list.map(projectJson) });
    }],
    ["POST", /^\/api\/projects$/, async (req, res) => {
      const b = JSON.parse((await readRaw(req)).toString("utf8") || "{}") as Json;
      if (typeof b.name !== "string" || !b.name.trim() || b.name.length > 200) return error(res, 400, "bad_request", "name: 1 to 200 characters");
      const p: Json = { id: nextProjectId++, name: b.name, description: typeof b.description === "string" ? b.description : "", settings: (b.settings as Json) ?? {}, eval: false, created_at: now(), updated_at: now() };
      projects.push(p);
      send(res, 201, projectJson(p));
    }],
    ["GET", /^\/api\/projects\/(\d+)$/, (_q, res, m) => {
      const p = findProject(m[1]!);
      p ? send(res, 200, projectJson(p)) : error(res, 404, "not_found", "project not found");
    }],
    ["PATCH", /^\/api\/projects\/(\d+)$/, async (req, res, m) => {
      const p = findProject(m[1]!);
      const b = JSON.parse((await readRaw(req)).toString("utf8") || "{}") as Json;
      if (!p) return error(res, 404, "not_found", "project not found");
      if (b.name !== undefined && (typeof b.name !== "string" || !b.name.trim())) return error(res, 400, "bad_request", "name: 1 to 200 characters");
      for (const k of ["name", "description", "settings"]) if (b[k] !== undefined) p[k] = b[k];
      p.updated_at = now();
      send(res, 200, projectJson(p));
    }],
    ["DELETE", /^\/api\/projects\/(\d+)$/, (_q, res, m) => {
      const p = findProject(m[1]!);
      if (!p) return error(res, 404, "not_found", "project not found");
      const pid = p.id as number;
      if (ctx.chats.some((c) => c.project_id === pid && ctx.busyChat(c.id as number))) return error(res, 409, "chat_busy", "a chat of this project is generating");
      projects.splice(projects.indexOf(p), 1);
      for (let i = ctx.chats.length - 1; i >= 0; i--) if (ctx.chats[i]!.project_id === pid) ctx.chats.splice(i, 1);
      for (let i = docs.length - 1; i >= 0; i--) if (docs[i]!.project_id === pid) docs.splice(i, 1);
      for (let i = tables.length - 1; i >= 0; i--) if (tables[i]!.project_id === pid) tables.splice(i, 1);
      send(res, 204);
    }],

    ["GET", /^\/api\/projects\/(\d+)\/documents$/, (_q, res, m) => {
      if (!findProject(m[1]!)) return error(res, 404, "not_found", "project not found");
      const list = docs.filter((d) => d.project_id === Number(m[1])).sort((a, b) => String(a.path).localeCompare(String(b.path)));
      const counts = { pending: 0, indexing: 0, ready: 0, error: 0 } as Record<string, number>;
      for (const d of list) counts[d.status as string]!++;
      send(res, 200, { documents: list, counts });
    }],
    ["POST", /^\/api\/projects\/(\d+)\/documents$/, async (req, res, m) => {
      const p = findProject(m[1]!);
      const { raw, type } = await body(req);
      if (!p) return error(res, 404, "not_found", "project not found");
      if (raw.length > MAX_BODY) return error(res, 413, "too_large", "request body larger than 64 MiB");
      const items: [string, Buffer][] = [];
      if (type.startsWith("multipart/form-data")) {
        const parts = parseMultipart(raw, type);
        if (!parts) return error(res, 400, "bad_request", "unreadable multipart body");
        const files = parts.filter((x) => x.filename !== null);
        const pathsPart = parts.find((x) => x.name === "paths" && x.filename === null);
        const prefix = parts.find((x) => x.name === "prefix" && x.filename === null)?.data.toString("utf8") ?? "";
        let paths: unknown = null;
        if (pathsPart) {
          try { paths = JSON.parse(pathsPart.data.toString("utf8")); } catch { return error(res, 400, "bad_request", "paths: a JSON array of strings"); }
          if (!Array.isArray(paths) || paths.length !== files.length) return error(res, 400, "bad_request", "paths: one string per file");
        }
        files.forEach((f, i) => {
          let pth = Array.isArray(paths) && typeof paths[i] === "string" ? (paths[i] as string) : f.filename!;
          if (prefix) pth = `${prefix}/${pth}`;
          items.push([pth, f.data]);
        });
      } else {
        const b = JSON.parse(raw.toString("utf8") || "{}") as Json;
        const list = Array.isArray(b.documents) ? (b.documents as Json[]) : [b];
        for (const d of list) {
          if (typeof d.path !== "string" || typeof d.content !== "string") return error(res, 400, "bad_request", "expected {path, content} or {documents: [{path, content}, ...]}");
          items.push([d.path, Buffer.from(d.content)]);
        }
      }
      if (!items.length) return error(res, 400, "bad_request", "no document in the request");
      if (items.length > MAX_FILES) return error(res, 400, "bad_request", `at most ${MAX_FILES} documents per request`);
      const clean: [string, string][] = [];
      for (const [pth, data] of items) {
        const c = cleanPath(pth);
        if (!c) return error(res, 400, "bad_request", `"${pth}": not a usable relative path`);
        if (!kindOf(c)) return error(res, 400, "bad_request", `${c}: only .md, .mdx and .markdown files are accepted`);
        if (data.length > MAX_FILE_BYTES) return error(res, 400, "bad_request", `${c}: larger than 4 MiB`);
        const text = new TextDecoder("utf-8", { fatal: true });
        try { clean.push([c, text.decode(data)]); } catch { return error(res, 400, "bad_request", `${c}: not UTF-8`); }
      }
      const out = clean.map(([pth, content]) => addDocument(p.id as number, pth, content));
      touch(p.id as number);
      send(res, 202, { documents: out });
    }],
    ["GET", /^\/api\/documents\/(\d+)$/, (_q, res, m, url) => {
      const d = docs.find((x) => x.id === Number(m[1]));
      if (!d) return error(res, 404, "not_found", "document not found");
      send(res, 200, documentDetail(d, ["true", "1"].includes(url.searchParams.get("content") ?? "")));
    }],
    ["DELETE", /^\/api\/documents\/(\d+)$/, (_q, res, m) => {
      const i = docs.findIndex((x) => x.id === Number(m[1]));
      if (i < 0) return error(res, 404, "not_found", "document not found");
      const [d] = docs.splice(i, 1);
      for (let j = tables.length - 1; j >= 0; j--) if (tables[j]!.document_id === d!.id) tables.splice(j, 1);
      touch(d!.project_id as number);
      send(res, 204);
    }],
    ["POST", /^\/api\/documents\/(\d+)\/reindex$/, async (req, res, m) => {
      await readRaw(req);
      const d = docs.find((x) => x.id === Number(m[1]));
      if (!d) return error(res, 404, "not_found", "document not found");
      ingest(d);
      send(res, 202, d);
    }],

    ["GET", /^\/api\/projects\/(\d+)\/tables$/, (_q, res, m) => {
      if (!findProject(m[1]!)) return error(res, 404, "not_found", "project not found");
      send(res, 200, { tables: tables.filter((t) => t.project_id === Number(m[1])), sandbox: true });
    }],
    ["POST", /^\/api\/projects\/(\d+)\/tables$/, async (req, res, m) => {
      const p = findProject(m[1]!);
      const { raw, type } = await body(req);
      if (!p) return error(res, 404, "not_found", "project not found");
      const files: { csv: string; fileName: string; name: string | undefined; replace: boolean }[] = [];
      if (type.startsWith("multipart/form-data")) {
        const parts = parseMultipart(raw, type) ?? [];
        const fileParts = parts.filter((x) => x.filename !== null);
        const name = parts.find((x) => x.name === "name" && x.filename === null)?.data.toString("utf8");
        const rep = parts.find((x) => x.name === "replace" && x.filename === null)?.data.toString("utf8");
        for (const f of fileParts) files.push({ csv: f.data.toString("utf8"), fileName: f.filename!, name: fileParts.length === 1 ? name : undefined, replace: rep === "true" || rep === "1" });
      } else {
        const b = JSON.parse(raw.toString("utf8") || "{}") as Json;
        if (typeof b.csv !== "string") return error(res, 400, "bad_request", "csv: required");
        files.push({ csv: b.csv, fileName: typeof b.file_name === "string" ? b.file_name : "table.csv", name: b.name as string | undefined, replace: b.replace === true });
      }
      if (!files.length) return error(res, 400, "bad_request", "no CSV file in the request");
      const out: Json[] = [];
      for (const f of files) {
        const r = importCsv(p.id as number, f.csv, f.fileName, f.name, f.replace);
        if ("error" in r) return error(res, ...(r.error as [number, string, string]));
        out.push(r);
      }
      touch(p.id as number);
      send(res, 201, { tables: out });
    }],
    ["GET", /^\/api\/projects\/(\d+)\/tables\/([^/]+)$/, (_q, res, m) => {
      const t = tables.find((x) => x.project_id === Number(m[1]) && x.name === decodeURIComponent(m[2]!));
      if (!t) return error(res, 404, "not_found", "table not found");
      send(res, 200, { ...t, preview: tableRows.get(t.id as number) ?? [] });
    }],
    ["DELETE", /^\/api\/projects\/(\d+)\/tables\/([^/]+)$/, (_q, res, m) => {
      const i = tables.findIndex((x) => x.project_id === Number(m[1]) && x.name === decodeURIComponent(m[2]!));
      if (i < 0) return error(res, 404, "not_found", "table not found");
      tables.splice(i, 1);
      send(res, 204);
    }],

    ["POST", /^\/api\/projects\/(\d+)\/search$/, async (req, res, m) => {
      const b = JSON.parse((await readRaw(req)).toString("utf8") || "{}") as Json;
      if (!findProject(m[1]!)) return error(res, 404, "not_found", "project not found");
      if (typeof b.query !== "string" || !b.query.trim()) return error(res, 400, "bad_request", "query: required");
      // One recorded search: same candidates whatever the query; `rerank: false` keeps the fused order.
      const r = structuredClone(rest("search.json"));
      r.query = b.query;
      const rerank = b.rerank !== false;
      await new Promise((ok) => setTimeout(ok, (rerank ? 900 : 60) * ctx.speed));
      if (!rerank) {
        const cands = r.candidates as Json[];
        for (const c of cands) c.score = null;
        cands.sort((a, b2) => (b2.rrf as number) - (a.rrf as number));
        r.reranked = false;
        r.best_score = null;
        delete (r.timings as Json).rerank_ms;
        r.passages = cands.slice(0, typeof b.k === "number" ? b.k : 5).map((c) => ({ ...c }));
      } else if (typeof b.k === "number") {
        const cands = [...(r.candidates as Json[])].sort((a, b2) => (b2.score as number) - (a.score as number));
        r.passages = cands.slice(0, b.k as number).map((c) => ({ ...c, text: c.text ?? "" }));
      }
      send(res, 200, r);
    }],
  ];

  return { routes, workshopId };
}
