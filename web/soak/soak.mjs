// Soak test (plan M3.5, spec phase 8): hours of mixed use against a running
// doli-server with the real engines, sampling memory once a minute, then a
// leak analysis. Run through soak/run.sh, which starts a server on its own
// database; or directly:
//
//   node soak/soak.mjs --base http://127.0.0.1:18430 --hours 8 --out DIR --db doli_soak
//   node soak/soak.mjs --analyze DIR
//
// The mix, chosen at random by weight:
//   UI turns         typed into the chat page of a browser tab that is never
//                    reloaded (client-side navigation only), multi-turn chats
//   project turns    retrieval over the repository's docs (API, SSE)
//   cancelled turns  stopped after 20 tokens
//   image turns      a generated PNG (vision on the 3080 Ti)
//   replays          of recent runs
//   document churn   re-upload of a changed document (ingest, aux engine)
//   reads            search, analytics, run frames (the dashboard's queries)
// plus a context-mode switch between the served model's two smallest modes
// (Inkling 32k <-> 64k, Qwen4 64k <-> 256k) every 25 minutes, one turn in its
// largest mode every 2 hours, an agent session over /v1 (four tool rounds,
// which switches the engine up to the agents' mode, settings api.context_mode)
// every 40 minutes, and a two-case evaluation run every 2 hours. A second tab
// keeps the dashboard open on the live feed the whole time. The model is the
// one the server serves (doli-server --model, run.sh's DOLI_SOAK_MODEL).
//
// Samples (samples.jsonl): RSS, threads and descriptors of doli-server and
// both engines, GPU memory per engine, the database size, and each tab's JS
// heap after a forced garbage collection. Every action goes to events.jsonl.

import { chromium } from "@playwright/test";
import { execFileSync } from "node:child_process";
import { appendFileSync, existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { deflateSync } from "node:zlib";
import path from "node:path";
import { fileURLToPath } from "node:url";

const args = Object.fromEntries(
  process.argv.slice(2).reduce((acc, a, i, all) => (a.startsWith("--") ? [...acc, [a.slice(2), all[i + 1]?.startsWith("--") ? "1" : all[i + 1] ?? "1"]] : acc), []),
);
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");

if (args.analyze) {
  analyze(args.analyze);
  process.exit(0);
}

const BASE = args.base ?? "http://127.0.0.1:18430";
const HOURS = Number(args.hours ?? 8);
const OUT = args.out ?? "soak-out";
const DB = args.db ?? "doli_soak";
const END = Date.now() + HOURS * 3600_000;
const T0 = Date.now();
mkdirSync(OUT, { recursive: true });

const log = (file, rec) => appendFileSync(path.join(OUT, file), JSON.stringify({ t: (Date.now() - T0) / 1000, ...rec }) + "\n");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const pick = (xs) => xs[Math.floor(Math.random() * xs.length)];

async function api(method, p, body) {
  const r = await fetch(BASE + p, {
    method,
    headers: body === undefined ? {} : { "content-type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  const text = await r.text();
  let json;
  try {
    json = text ? JSON.parse(text) : undefined;
  } catch {
    json = undefined;
  }
  return { status: r.status, json, text };
}

/** A turn over SSE: resolves with the last event's name and the token count. */
async function turn(chatId, content, { maxTokens = 384, images, cancelAfter } = {}) {
  const body = { content, max_tokens: maxTokens };
  if (images) body.images = images;
  const r = await fetch(`${BASE}/api/chats/${chatId}/messages`, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
  if (r.status !== 200 || !r.body) return { last: `http_${r.status}`, tokens: 0, detail: (await r.text()).slice(0, 200) };
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = "", ev = "", last = "", tokens = 0, detail = "", cancelled = false;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, i);
      buf = buf.slice(i + 1);
      if (line.startsWith("event: ")) ev = line.slice(7);
      else if (line.startsWith("data: ")) {
        last = ev;
        if (ev === "token" || ev === "reasoning") tokens++;
        if (ev === "error") detail = line.slice(6, 200);
        if (cancelAfter && !cancelled && tokens >= cancelAfter) {
          cancelled = true;
          void api("POST", "/api/generation/cancel", { chat_id: chatId });
        }
      }
    }
  }
  return { last, tokens, detail };
}

// --- Fixtures ---------------------------------------------------------------------------

const QUESTIONS = [
  "Explain how a bicycle derailleur works, briefly.",
  "Write a haiku about winter tea.",
  "What are three differences between TCP and UDP?",
  "Summarise the causes of the French Revolution in four sentences.",
  "Give me a quick recipe for lentil soup.",
  "What is 17 * 23? Show the steps.",
  "List five uses of a Raspberry Pi.",
  "Why is the sky blue? One paragraph.",
  "Translate 'good morning, how are you?' into Spanish, French and German.",
  "Write a Python function that reverses the words in a sentence.",
  "What should I check before a long hike?",
  "Compare arrays and linked lists in a short table.",
];
const FOLLOW_UPS = ["Can you make that shorter?", "Give one more example.", "Why?", "Now explain it to a child.", "What are the trade-offs?"];
const PROJECT_QUESTIONS = [
  "How does the server restart a crashed engine?",
  "What context modes does Doli support and what do they cost?",
  "Which GPU holds the loop layers, according to the plan?",
  "What does the routing grid show?",
  "How are documents chunked and indexed?",
  "What is open item P3-c about?",
  "How does replay check a run?",
  "What are the test tiers?",
];

function png(w, h, seed) {
  const crcTable = Array.from({ length: 256 }, (_, n) => {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    return c >>> 0;
  });
  const crc = (b) => {
    let c = 0xffffffff;
    for (const x of b) c = crcTable[(c ^ x) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  };
  const chunk = (type, data) => {
    const len = Buffer.alloc(4);
    len.writeUInt32BE(data.length);
    const td = Buffer.concat([Buffer.from(type), data]);
    const c = Buffer.alloc(4);
    c.writeUInt32BE(crc(td));
    return Buffer.concat([len, td, c]);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0);
  ihdr.writeUInt32BE(h, 4);
  ihdr[8] = 8;
  ihdr[9] = 2;
  const raw = Buffer.alloc((w * 3 + 1) * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const o = y * (w * 3 + 1) + 1 + x * 3;
      raw[o] = (x * 255) / w;
      raw[o + 1] = (y * 255) / h;
      raw[o + 2] = ((x + y + seed * 40) % 64) < 32 ? 220 : 30;
    }
  return Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk("IHDR", ihdr), chunk("IDAT", deflateSync(raw)), chunk("IEND", Buffer.alloc(0))]);
}

function projectDocs() {
  const files = ["docs/doli_spec.md", "docs/doli_plan.md", "docs/contracts/frontend.md", "docs/contracts/ipc.md", "deploy/install.md", "deploy/postgres.md", "deploy/models.md"];
  for (const f of readdirSync(path.join(ROOT, "docs/reports")).filter((x) => x.endsWith(".md")).slice(0, 12)) files.push(`docs/reports/${f}`);
  return files.filter((f) => existsSync(path.join(ROOT, f))).map((f) => ({ path: f, content: readFileSync(path.join(ROOT, f), "utf8") }));
}

// --- Sampling ---------------------------------------------------------------------------

function procStats(pid) {
  if (!pid) return null;
  try {
    const st = readFileSync(`/proc/${pid}/status`, "utf8");
    const num = (k) => Number(st.match(new RegExp(`^${k}:\\s+(\\d+)`, "m"))?.[1] ?? NaN);
    // RssFile is mostly the memory-mapped model; RssAnon is what a leak grows.
    return { pid, rss_kib: num("VmRSS"), anon_kib: num("RssAnon"), file_kib: num("RssFile"), hwm_kib: num("VmHWM"), threads: num("Threads"), fds: readdirSync(`/proc/${pid}/fd`).length };
  } catch {
    return { pid, gone: true };
  }
}

function gpuByPid() {
  try {
    const out = execFileSync("nvidia-smi", ["--query-compute-apps=pid,gpu_bus_id,used_memory", "--format=csv,noheader,nounits"], { encoding: "utf8" });
    const m = {};
    for (const line of out.trim().split("\n")) {
      const [pid, bus, mib] = line.split(",").map((s) => s.trim());
      (m[pid] ??= {})[bus] = Number(mib);
    }
    return m;
  } catch {
    return {};
  }
}

function dbBytes() {
  try {
    return Number(execFileSync("psql", ["-d", DB, "-Atc", "select pg_database_size(current_database())"], { encoding: "utf8" }).trim());
  } catch {
    return null;
  }
}

async function heap(cdp) {
  try {
    await cdp.send("HeapProfiler.collectGarbage");
    const { metrics } = await cdp.send("Performance.getMetrics");
    const g = (n) => metrics.find((m) => m.name === n)?.value;
    return { js_heap_mib: g("JSHeapUsedSize") / 2 ** 20, nodes: g("Nodes"), listeners: g("JSEventListeners"), documents: g("Documents") };
  } catch (e) {
    return { error: String(e).slice(0, 120) };
  }
}

// --- Main -------------------------------------------------------------------------------

const counts = {};
const count = (k) => (counts[k] = (counts[k] ?? 0) + 1);

// An agent conversation over /v1 (docs/contracts/openai.md): a tool the model
// may call, the client answering each call, up to `rounds` requests. Records
// the reuse of each round, which the session index should keep high.
const AGENT_TOOLS = [{ type: "function", function: { name: "read_file", description: "Read a file of the repository.",
  parameters: { type: "object", properties: { path: { type: "string" } }, required: ["path"] } } }];
async function agentSession(rounds) {
  const docs = projectDocs();
  const messages = [
    { role: "system", content: "You are a coding agent. Use read_file to look at files before answering." },
    { role: "user", content: `Read ${pick(docs).path} and summarise what it specifies in three sentences.` },
  ];
  const out = { rounds: 0, reused: [], status: [] };
  for (let i = 0; i < rounds; i++) {
    const r = await api("POST", "/v1/chat/completions", { model: "soak", messages, tools: AGENT_TOOLS, max_completion_tokens: 2048 });
    out.status.push(r.status);
    if (r.status !== 200) break;
    out.rounds++;
    out.reused.push(r.json.usage?.prompt_tokens_details?.cached_tokens ?? 0);
    const msg = r.json.choices[0].message;
    messages.push(msg);
    const calls = msg.tool_calls ?? [];
    if (!calls.length) {
      if (i + 1 < rounds) messages.push({ role: "user", content: pick(FOLLOW_UPS) });
      continue;
    }
    for (const c of calls) {
      let p = "";
      try { p = JSON.parse(c.function.arguments).path ?? ""; } catch { /* the reply says so */ }
      const d = docs.find((x) => x.path === p || x.path.endsWith(p));
      messages.push({ role: "tool", tool_call_id: c.id, content: d ? d.content.slice(0, 6000) : `No such file: ${p}` });
    }
  }
  out.last = out.status.every((x) => x === 200) ? "done" : `http ${out.status.at(-1)}`;
  return out;
}

async function main() {
  const health = await api("GET", "/api/health");
  if (health.json?.status !== "ok") throw new Error(`server not healthy: ${health.text}`);
  const sys0 = (await api("GET", "/api/system")).json;
  const serverPid = Number(args["server-pid"] ?? sys0.server.pid);
  writeFileSync(path.join(OUT, "meta.json"), JSON.stringify({ base: BASE, hours: HOURS, db: DB, started: new Date().toISOString(), server: sys0.server, plan: sys0.llm?.plan?.id ?? null }, null, 2));

  // A project with the repository's documentation.
  const proj = (await api("POST", "/api/projects", { name: "Soak: Doli docs" })).json;
  const docs = projectDocs();
  const up = await api("POST", `/api/projects/${proj.id}/documents`, { documents: docs });
  log("events.jsonl", { kind: "setup", docs: docs.length, status: up.status });
  for (let i = 0; i < 120; i++) {
    const d = (await api("GET", `/api/projects/${proj.id}/documents`)).json?.documents ?? [];
    if (d.length && d.every((x) => x.status === "ready" || x.status === "error")) break;
    await sleep(5000);
  }
  const evalCases = ((await api("GET", "/api/evals")).json?.set?.cases ?? []).map((c) => c.name);

  // The browser: a dashboard tab and a chat tab, neither ever reloaded after the first load.
  const browser = await chromium.launch({ args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist", "--js-flags=--expose-gc"] });
  const ctx = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const dash = await ctx.newPage();
  const chat = await ctx.newPage();
  const consoleErrors = [];
  for (const [name, p] of [["dashboard", dash], ["chat", chat]]) {
    p.on("console", (m) => m.type() === "error" && consoleErrors.length < 500 && consoleErrors.push(`${name}: ${m.text()}`.slice(0, 300)));
    p.on("pageerror", (e) => consoleErrors.length < 500 && consoleErrors.push(`${name}: page error: ${e.message}`.slice(0, 300)));
  }
  await dash.goto(BASE + "/dashboard");
  await chat.goto(BASE + "/chat");
  const cdpDash = await ctx.newCDPSession(dash);
  const cdpChat = await ctx.newCDPSession(chat);
  await cdpDash.send("Performance.enable");
  await cdpChat.send("Performance.enable");

  const navigate = (p, to) => p.evaluate((u) => {
    history.pushState({}, "", u);
    dispatchEvent(new PopStateEvent("popstate"));
  }, to);

  // The served model's modes and layout (openapi ModelInfo).
  const modes = (sys0.model?.modes ?? []).map((m) => m.name);
  const small = modes.length >= 2 ? [modes[0], modes[1]] : ["32k", "64k"];
  const largest = modes.at(-1) ?? "128k";
  const coactivation = sys0.model?.layout?.loop ? "layer=9&pass=2" : `layer=${Math.floor((sys0.model?.layout?.layers ?? 40) / 2) - 1}&pass=0`;
  let mode = sys0.llm?.mode ?? small[1];
  let uiChat = null, uiTurns = 0, adhocChat = null, adhocTurns = 0;
  let nextModeSwitch = Date.now() + 25 * 60_000, nextLargest = Date.now() + 2 * 3600_000, nextEval = Date.now() + 3600_000;
  let nextAgent = Date.now() + 10 * 60_000;
  let samples = 0;

  const sample = async () => {
    const sys = (await api("GET", "/api/system")).json ?? {};
    const gpu = gpuByPid();
    const eng = (role) => {
      const e = sys.engines?.[role];
      const st = procStats(e?.pid);
      return { state: e?.state, starts: e?.starts, ...st, gpu_mib: e?.pid ? gpu[String(e.pid)] ?? null : null };
    };
    log("samples.jsonl", {
      mode: sys.llm?.mode ?? null,
      server: procStats(serverPid),
      llm: eng("llm"),
      aux: eng("aux"),
      db_bytes: dbBytes(),
      dashboard: await heap(cdpDash),
      chat: await heap(cdpChat),
      counts: { ...counts },
    });
    samples++;
  };
  let lastSample = 0;

  const ACTIONS = [
    [30, "ui_turn"], [22, "project_turn"], [8, "adhoc_turn"], [8, "cancelled_turn"], [4, "image_turn"],
    [8, "replay"], [6, "doc_churn"], [8, "reads"], [6, "browse"],
  ];
  const total = ACTIONS.reduce((s, [w]) => s + w, 0);
  const choose = () => {
    let r = Math.random() * total;
    for (const [w, a] of ACTIONS) if ((r -= w) < 0) return a;
    return ACTIONS[0][1];
  };

  while (Date.now() < END) {
    if (Date.now() - lastSample >= 60_000) {
      lastSample = Date.now();
      await sample();
    }
    let action = choose();
    if (Date.now() >= nextModeSwitch) action = "mode_switch";
    else if (Date.now() >= nextLargest) action = "turn_largest";
    else if (Date.now() >= nextAgent) action = "agent_session";
    else if (Date.now() >= nextEval && evalCases.length) action = "eval";
    const t = Date.now();
    let result = {};
    try {
      switch (action) {
        case "ui_turn": {
          if (!uiChat || uiTurns >= 5) {
            uiChat = (await api("POST", "/api/chats", {})).json.id;
            uiTurns = 0;
            await navigate(chat, `/chat/${uiChat}`);
          }
          await chat.getByLabel("Message").fill(uiTurns === 0 ? pick(QUESTIONS) : pick(FOLLOW_UPS));
          await chat.getByRole("button", { name: "Send" }).click();
          await chat.getByRole("button", { name: "Stop" }).waitFor({ state: "visible", timeout: 60_000 }).catch(() => undefined);
          await chat.getByRole("button", { name: "Send" }).waitFor({ state: "visible", timeout: 15 * 60_000 });
          uiTurns++;
          result = { chat: uiChat, turn: uiTurns };
          break;
        }
        case "project_turn": {
          const c = (await api("POST", "/api/chats", { project_id: proj.id })).json.id;
          result = await turn(c, pick(PROJECT_QUESTIONS), { maxTokens: 512 });
          break;
        }
        case "adhoc_turn": {
          if (!adhocChat || adhocTurns >= 6) {
            adhocChat = (await api("POST", "/api/chats", {})).json.id;
            adhocTurns = 0;
          }
          result = await turn(adhocChat, adhocTurns ? pick(FOLLOW_UPS) : pick(QUESTIONS), { maxTokens: 256 });
          adhocTurns++;
          break;
        }
        case "cancelled_turn": {
          const c = (await api("POST", "/api/chats", {})).json.id;
          result = await turn(c, pick(QUESTIONS), { maxTokens: 1024, cancelAfter: 20 });
          break;
        }
        case "image_turn": {
          const c = (await api("POST", "/api/chats", {})).json.id;
          const img = png(320, 240, Math.floor(Math.random() * 10));
          result = await turn(c, "Describe this image in one sentence.", { maxTokens: 768, images: [`data:image/png;base64,${img.toString("base64")}`] });
          break;
        }
        case "replay": {
          const runs = (await api("GET", "/api/runs?kind=chat&limit=20")).json?.runs ?? [];
          const r = runs.filter((x) => x.context_mode === mode)[0] ?? runs[0];
          if (!r) break;
          const rep = await api("POST", `/api/runs/${r.id}/replay`);
          result = { status: rep.status, match: rep.json?.match, exact: rep.json?.exact_expected, code: rep.json?.error?.code };
          break;
        }
        case "doc_churn": {
          const d = pick(docs);
          const content = d.content + `\n\n<!-- soak revision ${Date.now()} -->\n`;
          const r = await api("POST", `/api/projects/${proj.id}/documents`, { documents: [{ path: d.path, content }] });
          result = { status: r.status, path: d.path };
          break;
        }
        case "reads": {
          const q = pick(PROJECT_QUESTIONS);
          const s = await api("POST", `/api/projects/${proj.id}/search`, { query: q });
          const a = await Promise.all(["/api/analytics/experts", "/api/analytics/loop", "/api/analytics/throughput", `/api/analytics/coactivation?${coactivation}&top=200`].map((p) => api("GET", p)));
          const runs = (await api("GET", "/api/runs?limit=5")).json?.runs ?? [];
          const fr = runs[0] ? await fetch(`${BASE}/api/runs/${runs[0].id}/frames`).then((r) => r.arrayBuffer().then((b) => [r.status, b.byteLength])) : [0, 0];
          result = { search: s.status, analytics: a.map((x) => x.status), frames: fr };
          break;
        }
        case "browse": {
          // Client-side navigation through the screens in the chat tab.
          for (const to of ["/runs", "/system", "/library", "/projects", `/projects/${proj.id}`, "/settings", uiChat ? `/chat/${uiChat}` : "/chat"]) {
            await navigate(chat, to);
            await sleep(1500);
          }
          const runs = (await api("GET", "/api/runs?limit=3")).json?.runs ?? [];
          if (runs[0]) {
            await navigate(chat, `/runs/${runs[0].id}`);
            await sleep(2000);
          }
          await navigate(chat, uiChat ? `/chat/${uiChat}` : "/chat");
          break;
        }
        case "mode_switch": {
          mode = mode === small[1] ? small[0] : small[1];
          const r = await api("POST", "/api/system/context-mode", { mode });
          result = { mode, status: r.status, body: r.text.slice(0, 200) };
          nextModeSwitch = Date.now() + 25 * 60_000;
          break;
        }
        case "turn_largest": {
          const c = (await api("POST", "/api/chats", { context_mode: largest })).json.id;
          result = await turn(c, pick(QUESTIONS), { maxTokens: 256 });
          result.mode = largest;
          const back = await api("POST", "/api/system/context-mode", { mode });
          result.back = back.status;
          nextLargest = Date.now() + 2 * 3600_000;
          break;
        }
        case "agent_session": {
          result = await agentSession(4);
          // Back to the chats' mode, as a user returning from VS Code would find it.
          const back = await api("POST", "/api/system/context-mode", { mode });
          result.back = back.status;
          nextAgent = Date.now() + 40 * 60_000;
          break;
        }
        case "eval": {
          const r = await api("POST", "/api/evals/runs", { cases: evalCases.slice(0, 2) });
          const id = r.json?.id;
          for (let i = 0; id && i < 180; i++) {
            const st = (await api("GET", `/api/evals/runs/${id}`)).json?.run?.status;
            if (st && st !== "running") {
              result = { id, status: st };
              break;
            }
            await sleep(5000);
          }
          nextEval = Date.now() + 2 * 3600_000;
          break;
        }
      }
      count(action);
      const ok = !(typeof result.last === "string" && !["done", ""].includes(result.last)) || action === "cancelled_turn";
      if (!ok) count(`${action}_failed`);
      log("events.jsonl", { kind: action, ms: Date.now() - t, ok, ...result });
    } catch (e) {
      count(`${action}_failed`);
      log("events.jsonl", { kind: action, ms: Date.now() - t, ok: false, error: String(e).slice(0, 300) });
      await sleep(5000);
    }
  }
  await sample();
  writeFileSync(path.join(OUT, "console-errors.json"), JSON.stringify(consoleErrors, null, 2));
  await browser.close();
  log("events.jsonl", { kind: "end", samples, counts });
}

// --- Analysis ---------------------------------------------------------------------------

function slope(points) {
  // Least squares, per hour.
  const n = points.length;
  if (n < 3) return NaN;
  const mx = points.reduce((s, p) => s + p[0], 0) / n, my = points.reduce((s, p) => s + p[1], 0) / n;
  let sxy = 0, sxx = 0;
  for (const [x, y] of points) {
    sxy += (x - mx) * (y - my);
    sxx += (x - mx) ** 2;
  }
  return (sxy / sxx) * 3600;
}

function analyze(dir) {
  const rows = readFileSync(path.join(dir, "samples.jsonl"), "utf8").trim().split("\n").map((l) => JSON.parse(l));
  const events = existsSync(path.join(dir, "events.jsonl")) ? readFileSync(path.join(dir, "events.jsonl"), "utf8").trim().split("\n").map((l) => JSON.parse(l)) : [];
  const hours = rows.at(-1).t / 3600;
  const warm = Math.min(3600, rows.at(-1).t / 4); // the first hour (or quarter) is warm-up
  const steady = rows.filter((r) => r.t >= warm);
  const series = {
    "doli-server RSS (MiB)": (r) => r.server?.rss_kib / 1024,
    "doli-server anonymous (MiB)": (r) => r.server?.anon_kib / 1024,
    "LLM engine anonymous (MiB)": (r) => r.llm?.anon_kib / 1024,
    "LLM engine RSS (MiB)": (r) => r.llm?.rss_kib / 1024,
    "aux engine anonymous (MiB)": (r) => r.aux?.anon_kib / 1024,
    "doli-server descriptors": (r) => r.server?.fds,
    "doli-server threads": (r) => r.server?.threads,
    "dashboard tab JS heap (MiB)": (r) => r.dashboard?.js_heap_mib,
    "chat tab JS heap (MiB)": (r) => r.chat?.js_heap_mib,
    "chat tab DOM nodes": (r) => r.chat?.nodes,
    "database (MiB)": (r) => r.db_bytes / 2 ** 20,
  };
  // GPU memory per engine and card, at the same context mode only (a switch changes the KV size).
  for (const role of ["llm", "aux"])
    for (const bus of new Set(rows.flatMap((r) => Object.keys(r[role]?.gpu_mib ?? {}))))
      for (const mode of new Set(rows.map((r) => r.mode)))
        series[`${role} GPU ${bus} at ${mode} (MiB)`] = (r) => (r.mode === mode ? r[role]?.gpu_mib?.[bus] : undefined);
  const out = [];
  for (const [name, f] of Object.entries(series)) {
    const pts = steady.map((r) => [r.t, f(r)]).filter(([, y]) => Number.isFinite(y));
    if (pts.length < 3) continue;
    const ys = pts.map((p) => p[1]);
    // Engines restart (crash or mode switch): measure each process life separately, take the worst.
    out.push({ series: name, first: ys[0], last: ys.at(-1), min: Math.min(...ys), max: Math.max(...ys), per_hour: slope(pts), samples: pts.length });
  }
  const kinds = {};
  for (const e of events) {
    if (!e.kind || e.kind === "end" || e.kind === "setup") continue;
    const k = (kinds[e.kind] ??= { n: 0, failed: 0, ms: 0 });
    k.n++;
    if (!e.ok) k.failed++;
    k.ms += e.ms ?? 0;
  }
  const restarts = { llm: Math.max(...rows.map((r) => r.llm?.starts ?? 0)), aux: Math.max(...rows.map((r) => r.aux?.starts ?? 0)) };
  const pids = { server: new Set(rows.map((r) => r.server?.pid)).size, llm: new Set(rows.map((r) => r.llm?.pid)).size, aux: new Set(rows.map((r) => r.aux?.pid)).size };
  const summary = { hours, warmup_s: warm, samples: rows.length, series: out, actions: kinds, engine_starts: restarts, distinct_pids: pids };
  writeFileSync(path.join(dir, "summary.json"), JSON.stringify(summary, null, 2));
  console.log(`soak: ${hours.toFixed(2)} h, ${rows.length} samples, steady from ${(warm / 60).toFixed(0)} min`);
  console.log("series".padEnd(40), "first".padStart(9), "last".padStart(9), "min".padStart(9), "max".padStart(9), "per hour".padStart(10));
  for (const s of out) console.log(s.series.padEnd(40), ...[s.first, s.last, s.min, s.max].map((v) => v.toFixed(1).padStart(9)), s.per_hour.toFixed(2).padStart(10));
  console.log("actions:", Object.entries(kinds).map(([k, v]) => `${k} ${v.n}${v.failed ? ` (${v.failed} failed)` : ""}`).join(", "));
  console.log("engine starts:", JSON.stringify(restarts), "distinct pids:", JSON.stringify(pids));
}

main().catch((e) => {
  log("events.jsonl", { kind: "fatal", error: String(e?.stack ?? e).slice(0, 2000) });
  console.error(e);
  process.exit(1);
});
