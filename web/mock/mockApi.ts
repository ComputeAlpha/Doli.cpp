// Mock mode (frontend.md §7): answers /api from docs/contracts/fixtures, so
// the app runs without the GPUs or doli-server. Used by `npm run dev:mock`
// and by the Playwright flows. The fixtures are real recorded exchanges that
// pass the contract checks; this replays them and keeps a little state
// (created chats, the active turn per chat) so flows behave sensibly.

import { existsSync, readFileSync } from "node:fs";
import type { IncomingMessage, ServerResponse } from "node:http";
import path from "node:path";
import type { Plugin } from "vite";
import { createControl } from "./control.ts";
import { v2LiveFrames } from "./frames2.ts";
import { createLibrary } from "./library.ts";
import { PROFILES, profileId, QWEN4, qwen4Experts, qwen4Loop, qwen4Throughput, type ProfileId } from "./profiles.ts";

type Json = Record<string, unknown>;
type Handler = (req: IncomingMessage, res: ServerResponse, m: RegExpMatchArray, url: URL) => void | Promise<void>;

export interface MockOptions {
  fixturesDir: string;
  /** The documents the fixtures' project was built from (eval/doli/reference). */
  referenceDir?: string;
  /** Multiplies every delay; 0 replays as fast as possible (tests). */
  speed?: number;
  /**
   * The model profile served by default (`inkling-2-mini` or `qwen4-35b-a3b`;
   * DOLI_MOCK_MODEL). A request's `doli_mock_model` cookie picks the other;
   * each profile keeps its own state.
   */
  model?: string | undefined;
}

/** The profile a request asks for: its `doli_mock_model` cookie, else the default. */
export function requestProfile(req: IncomingMessage, fallback: string | undefined): ProfileId {
  const c = /(?:^|;\s*)doli_mock_model=([^;]+)/.exec(req.headers.cookie ?? "")?.[1];
  return profileId(c ? decodeURIComponent(c) : fallback);
}

export function createMockHandler(opts: MockOptions) {
  const handlers = new Map<ProfileId, ReturnType<typeof createProfileHandler>>();
  return (req: IncomingMessage, res: ServerResponse, next: () => void) => {
    const id = requestProfile(req, opts.model);
    let h = handlers.get(id);
    if (!h) handlers.set(id, (h = createProfileHandler(opts, id)));
    return h(req, res, next);
  };
}

interface SseBlock {
  event: string;
  raw: string;
  data: Json;
}

function parseSse(text: string): SseBlock[] {
  const out: SseBlock[] = [];
  for (const block of text.split("\n\n")) {
    const lines = block.split("\n").filter((l) => l && !l.startsWith(":"));
    if (!lines.length) continue;
    const ev = lines.find((l) => l.startsWith("event: "))?.slice(7) ?? "message";
    const data = lines.filter((l) => l.startsWith("data: ")).map((l) => l.slice(6)).join("\n");
    out.push({ event: ev, raw: lines.join("\n") + "\n\n", data: JSON.parse(data) as Json });
  }
  return out;
}

function delayFor(b: SseBlock): number {
  switch (b.event) {
    case "token":
    case "reasoning":
      return 18; // about 55 tok/s, close to the engine
    case "citation":
      return 25;
    case "tool_result":
      return 350;
    case "status": {
      const s = b.data.state;
      if (s === "retrieved") return 900; // reranking dominates retrieval (M2.5)
      if (s === "generating") return 300;
      if (s === "tool") return 200;
      return 120;
    }
    default:
      return 100;
  }
}

function createProfileHandler(opts: MockOptions, id: ProfileId) {
  const dir = opts.fixturesDir;
  const speed = opts.speed ?? 1;
  const profile = PROFILES[id];
  const q4 = id === QWEN4;
  const rest = (name: string): Json => {
    const j = JSON.parse(readFileSync(path.join(dir, "rest", name), "utf8")) as Json;
    // The fixtures predate openapi 1.1.0: assistant messages record their model (the recorded ones are Inkling's).
    if (Array.isArray(j.messages)) for (const m of j.messages as Json[]) m.model_id = m.role === "assistant" ? "inkling-2-mini" : null;
    if (name === "analytics-loop.json") j.frame_version = 1;
    if (name.startsWith("analytics-") && j.filter) (j.filter as Json).model_id = id;
    return j;
  };
  const sse = (name: string) => parseSse(readFileSync(path.join(dir, "sse", name), "utf8"));
  const started = Date.now();

  // --- State seeded from the fixtures ---
  const chats = (rest("chats.json").chats as Json[]).map((c) => ({ ...c }));
  let nextChatId = Math.max(0, ...chats.map((c) => c.id as number)) + 1;
  let nextJobId = 1000;
  const turnsSent = new Map<number, number>();
  // Stored messages per chat, seeded from the recorded ones and grown by each replayed turn.
  const adhocMsgs = rest("messages-adhoc.json").messages as Json[];
  const projectMsgs = rest("messages-project.json").messages as Json[];
  const history = new Map<number, Json[]>();
  for (const c of chats)
    if ((c.message_count as number) > 0) history.set(c.id as number, structuredClone(c.project_id ? projectMsgs : adhocMsgs));
  let nextMessageId = 1000;
  /** The recorded messages of one turn: the user message and what its turn produced. */
  const recordedTurn = (msgs: Json[], userIndex: number): Json[] => {
    const users = msgs.filter((m) => m.role === "user");
    const u = users[Math.min(userIndex, users.length - 1)]!;
    return msgs.filter((m) => m === u || m.turn_of === u.id);
  };
  const active = new Map<number, { jobId: number; cancel: () => void }>();

  const send = (res: ServerResponse, status: number, body?: unknown, headers: Record<string, string> = {}) => {
    if (body === undefined) {
      res.writeHead(status, headers);
      res.end();
      return;
    }
    res.writeHead(status, { "Content-Type": "application/json; charset=utf-8", ...headers });
    res.end(JSON.stringify(body));
  };
  const error = (res: ServerResponse, status: number, code: string, message: string) =>
    send(res, status, { error: { code, message } });

  const library = createLibrary({
    rest, referenceDir: opts.referenceDir, speed, chats, send, error,
    busyChat: (id) => active.has(id),
  });

  const readBody = (req: IncomingMessage) =>
    new Promise<string>((resolve) => {
      let s = "";
      req.setEncoding("utf8");
      req.on("data", (c: string) => (s += c));
      req.on("end", () => resolve(s));
    });
  const jsonBody = async (req: IncomingMessage): Promise<Json> => {
    if (!(req.headers["content-type"] ?? "").includes("application/json")) {
      await readBody(req);
      return {};
    }
    const s = await readBody(req);
    return s ? (JSON.parse(s) as Json) : {};
  };
  const control = createControl({ rest, fixturesDir: dir, speed, jsonBody, send, error, profile });
  const findChat = (id: string) => chats.find((c) => c.id === Number(id));

  const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms * speed));

  function openSse(res: ServerResponse, headers: Record<string, string> = {}) {
    res.writeHead(200, {
      "Content-Type": "text/event-stream",
      "Cache-Control": "no-cache",
      Connection: "keep-alive",
      ...headers,
    });
    res.write(": doli\n\n");
    const keepAlive = setInterval(() => res.write(": keep-alive\n\n"), 15_000);
    res.on("close", () => clearInterval(keepAlive));
  }

  // --- Chat turn: replay a recorded stream ---
  const sendMessage: Handler = async (req, res, m) => {
    const chat = findChat(m[1]!);
    const raw = await readBody(req);
    let content = "";
    if ((req.headers["content-type"] ?? "").includes("application/json")) content = String((JSON.parse(raw || "{}") as Json).content ?? "");
    else content = /name="content"\r\n\r\n([\s\S]*?)\r\n--/.exec(raw)?.[1] ?? "";
    if (!chat) return error(res, 404, "not_found", "chat not found");
    if (active.has(chat.id as number)) return error(res, 409, "chat_busy", "a turn is already running in this chat");

    const n = turnsSent.get(chat.id as number) ?? 0;
    turnsSent.set(chat.id as number, n + 1);
    const file = chat.project_id ? (n === 0 ? "chat-project.sse" : "chat-project-followup.sse") : "chat-adhoc.sse";
    const blocks = sse(file);
    // As the server does (server/api/chats.cpp): an untitled chat is named after its first message.
    if (!(chat.title as string) && content) chat.title = content.slice(0, 80);
    const jobId = nextJobId++;
    const userId = nextMessageId++;
    let streamed = "";
    let cancelled = false;
    let closed = false;
    active.set(chat.id as number, { jobId, cancel: () => (cancelled = true) });
    res.on("close", () => (closed = true));

    openSse(res, { "X-Job-Id": String(jobId), "X-User-Message-Id": String(userId) });
    const write = (b: SseBlock, patch?: Json) => {
      if (closed) return;
      if (!patch) return void res.write(b.raw);
      res.write(`event: ${b.event}\ndata: ${JSON.stringify({ ...b.data, ...patch })}\n\n`);
    };
    try {
      for (const b of blocks) {
        if (closed) return;
        if (cancelled) {
          const done = sse("chat-cancelled.sse").find((x) => x.event === "done")!;
          write(done, { job_id: jobId, user_message_id: userId, message_id: nextMessageId, run_id: null, run_ids: [] });
          break;
        }
        await sleep(delayFor(b));
        if (b.event === "token") streamed += String(b.data.text);
        if (b.event === "queue") write(b, { job_id: jobId });
        else if (b.event === "done" || b.event === "error") write(b, { job_id: jobId, user_message_id: userId });
        else write(b);
      }
      // Store the turn as the server would: the user message, then the recorded turn's messages.
      const now = new Date().toISOString();
      const stored: Json[] = history.get(chat.id as number) ?? [];
      stored.push({ ...structuredClone(recordedTurn(adhocMsgs, 0)[0]!), id: userId, content, images: [], created_at: now });
      if (cancelled || closed) {
        stored.push({
          ...structuredClone(adhocMsgs.find((x) => x.role === "assistant")!),
          id: nextMessageId++, turn_of: userId, content: streamed, reasoning: null, status: "cancelled", citations: null, run_id: null, created_at: now, model_id: id,
        });
      } else {
        const turn = recordedTurn(chat.project_id ? projectMsgs : adhocMsgs, chat.project_id ? n : 0).slice(1);
        for (const x of turn) stored.push({ ...structuredClone(x), id: nextMessageId++, turn_of: userId, created_at: now, ...(x.role === "assistant" ? { model_id: id } : {}) });
      }
      history.set(chat.id as number, stored);
      chat.updated_at = new Date().toISOString();
      chat.message_count = (history.get(chat.id as number) ?? []).length;

    } finally {
      active.delete(chat.id as number);
      if (!closed) res.end();
    }
  };

  // --- Live feed: loop the recorded stats and frames ---
  const live: Handler = (req, res) => {
    const blocks = sse("live.sse");
    const stats = blocks.filter((b) => b.event === "stats");
    const frames = q4
      ? v2LiveFrames(240, { seed: 3 }).map((f) => ({ raw: `event: frame\ndata: ${JSON.stringify(f)}\n\n` }))
      : blocks.filter((b) => b.event === "frame").map((b) => ({ raw: b.raw.replace('data: {', 'data: {"version":1,') }));
    openSse(res);
    let i = 0;
    let f = 0;
    const tick = () => res.write(stats[i++ % stats.length]!.raw);
    tick();
    const st = setInterval(tick, 1000);
    const fr = frames.length ? setInterval(() => res.write(frames[f++ % frames.length]!.raw), 100) : undefined;
    req.on("close", () => {
      clearInterval(st);
      if (fr) clearInterval(fr);
    });
  };

  const fixture = (name: string): Handler => (_req, res) => send(res, 200, rest(name));

  const routes: [string, RegExp, Handler][] = [
    ["GET", /^\/api\/health$/, (_q, res) => {
      const h = rest("health.json");
      (h.server as Json).uptime_s = (Date.now() - started) / 1000;
      const hello = ((h.engines as Record<string, Json>).llm!.hello ?? {}) as Json;
      hello.mode = control.settings().context_mode;
      if (q4) Object.assign(hello, { models: ["Qwen4-35B-A3B-Q4_K_M.gguf"], max_ctx: 262144, drafter: true });
      send(res, 200, h);
    }],
    ["GET", /^\/api\/queue$/, (_q, res) => {
      const q = rest("queue.json");
      send(res, 200, q);
    }],
    ["GET", /^\/api\/analytics\/(experts|loop|throughput)$/, (q, res, m, u) => {
      if (!q4) return fixture(`analytics-${m[1]}.json`)(q, res, m, u);
      // The recorded Qwen4 analytics (fixtures/qwen4) when present, else synthetic ones.
      const rec = path.join(dir, "qwen4", "rest", `analytics-${m[1]}.json`);
      if (existsSync(rec)) {
        const j = JSON.parse(readFileSync(rec, "utf8")) as Json;
        return send(res, 200, j);
      }
      if (m[1] === "experts") return send(res, 200, qwen4Experts());
      if (m[1] === "loop") return send(res, 200, qwen4Loop());
      send(res, 200, qwen4Throughput(rest("analytics-throughput.json")));
    }],

    ["GET", /^\/api\/chats$/, (_q, res, _m, url) => {
      const pid = url.searchParams.get("project_id");
      const list = [...chats]
        .filter((c) => pid === null || c.project_id === Number(pid))
        .sort((a, b) => String(b.updated_at).localeCompare(String(a.updated_at)));
      const limit = Number(url.searchParams.get("limit") ?? 50);
      const offset = Number(url.searchParams.get("offset") ?? 0);
      send(res, 200, { chats: list.slice(offset, offset + limit), total: list.length });
    }],
    ["POST", /^\/api\/chats$/, async (req, res) => {
      const b = await jsonBody(req);
      const now = new Date().toISOString();
      const chat: Json = {
        id: nextChatId++,
        project_id: (b.project_id as number | null | undefined) ?? null,
        title: (b.title as string | undefined) ?? "",
        context_mode: (b.context_mode as string | undefined) ?? control.settings().context_mode,
        reasoning_effort: (b.reasoning_effort as unknown) ?? null,
        web_search_enabled: (b.web_search_enabled as boolean | undefined) ?? false,
        created_at: now,
        updated_at: now,
        message_count: 0,
      };
      chats.unshift(chat);
      send(res, 201, chat);
    }],
    ["GET", /^\/api\/chats\/(\d+)$/, (_q, res, m) => {
      const c = findChat(m[1]!);
      c ? send(res, 200, c) : error(res, 404, "not_found", "chat not found");
    }],
    ["PATCH", /^\/api\/chats\/(\d+)$/, async (req, res, m) => {
      const c = findChat(m[1]!);
      const b = await jsonBody(req);
      if (!c) return error(res, 404, "not_found", "chat not found");
      Object.assign(c, b, { updated_at: new Date().toISOString() });
      send(res, 200, c);
    }],
    ["DELETE", /^\/api\/chats\/(\d+)$/, (_q, res, m) => {
      const i = chats.findIndex((c) => c.id === Number(m[1]));
      if (i < 0) return error(res, 404, "not_found", "chat not found");
      if (active.has(chats[i]!.id as number)) return error(res, 409, "chat_busy", "a turn is running");
      chats.splice(i, 1);
      send(res, 204);
    }],
    ["GET", /^\/api\/chats\/(\d+)\/messages$/, (_q, res, m) => {
      const c = findChat(m[1]!);
      if (!c) return error(res, 404, "not_found", "chat not found");
      send(res, 200, { messages: history.get(c.id as number) ?? [] });
    }],
    ["POST", /^\/api\/chats\/(\d+)\/messages$/, sendMessage],
    ["POST", /^\/api\/generation\/cancel$/, async (req, res) => {
      const b = await jsonBody(req);
      for (const [chatId, t] of active) {
        if (b.chat_id === chatId || b.job_id === t.jobId) {
          t.cancel();
          return send(res, 200, { cancelled: true, job_id: t.jobId });
        }
      }
      send(res, 200, { cancelled: false, job_id: null });
    }],

    ...library.routes,
    ...control.routes,
    ["GET", /^\/api\/live$/, live],
  ];

  return async (req: IncomingMessage, res: ServerResponse, next: () => void) => {
    const url = new URL(req.url ?? "/", "http://mock");
    if (!url.pathname.startsWith("/api/") && !url.pathname.startsWith("/v1/")) return next();
    for (const [method, re, h] of routes) {
      const m = url.pathname.match(re);
      if (m && req.method === method) {
        try {
          await h(req, res, m, url);
        } catch (e) {
          if (!res.headersSent) error(res, 500, "internal", `mock: ${(e as Error).message}`);
        }
        return;
      }
    }
    error(res, 503, "unavailable", `mock mode: ${req.method} ${url.pathname} is not in the recorded fixtures`);
  };
}

export function mockApi(opts: MockOptions): Plugin {
  return {
    name: "doli-mock-api",
    configureServer(server) {
      server.middlewares.use(createMockHandler(opts));
    },
    configurePreviewServer(server) {
      server.middlewares.use(createMockHandler(opts));
    },
  };
}
