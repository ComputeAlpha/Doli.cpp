// Mock system controls, settings, prompt versions, evaluation and runs
// (plan M3.3). Seeded from the recorded fixtures. Behaviour follows
// doli-server: settings are range-checked per leaf (store/settings.cpp),
// mode switches and restarts answer with a job outcome after a delay
// (gen/control_jobs.cpp), evaluation runs progress case by case
// (eval/runner.cpp), and a replay adds a run of kind `replay`.

import { existsSync, readFileSync } from "node:fs";
import type { IncomingMessage, ServerResponse } from "node:http";
import path from "node:path";
import { encodeV2Frames } from "./frames2.ts";
import type { Route } from "./library.ts";
import { INKLING, modelInfo, PROFILES, profileSettings, QWEN4, qwen4Aggregates, qwen4Coactivation, qwen4System, type Profile } from "./profiles.ts";

type Json = Record<string, unknown>;

export interface ControlCtx {
  rest: (name: string) => Json;
  fixturesDir: string;
  speed: number;
  jsonBody: (req: IncomingMessage) => Promise<Json>;
  send: (res: ServerResponse, status: number, body?: unknown) => void;
  error: (res: ServerResponse, status: number, code: string, message: string) => void;
  /** The served model profile. */
  profile?: Profile;
}

const now = () => new Date().toISOString();
const clone = <T>(v: T): T => structuredClone(v);
const isObj = (v: unknown): v is Json => typeof v === "object" && v !== null && !Array.isArray(v);

type Leaf = [number, number, boolean] | string[] | "url" | "text" | "effort";
// store/settings.cpp check_leaf: [lo, hi, integer] or an enum.
const LEAVES: Record<string, Leaf> = {
  "sampler.temperature": [0, 5, false], "sampler.top_p": [0.01, 1, false], "sampler.top_k": [0, 32, true],
  "sampler.min_p": [0, 1, false], "sampler.repeat_penalty": [0.5, 3, false], "sampler.presence_penalty": [-2, 2, false],
  "sampler.frequency_penalty": [-2, 2, false], "sampler.penalty_last_n": [0, 8192, true], max_tokens: [16, 131072, true],
  context_mode: ["32k", "64k", "128k"], kv_precision: ["auto", "f16", "q8_0"],
  "reasoning_effort.adhoc": "effort", "reasoning_effort.project": "effort", "reasoning_effort.think_harder": "effort",
  "telemetry.tier_b_every": [0, 4096, true], "telemetry.live_fps": [1, 120, true], "vision.max_image_tokens": [1, 4096, true],
  "agent.max_tool_rounds": [0, 32, true], "agent.tool_result_tokens": [256, 32768, true], "agent.summary_tokens": [128, 8192, true],
  "budget.system_tools": [512, 16384, true], "budget.retrieved": [1024, 65536, true], "web_search.base_url": "url",
  "web_search.max_results": [1, 10, true], "web_search.timeout_ms": [1000, 120000, true], "web_search.fetch_max_chars": [1000, 200000, true],
  "table_query.statement_timeout_ms": [100, 60000, true], "table_query.max_rows": [1, 1000, true],
  "retrieval.chunk_tokens": [64, 4096, true], "retrieval.chunk_overlap": [0, 1024, true], "retrieval.dense_k": [1, 400, true],
  "retrieval.sparse_k": [1, 400, true], "retrieval.fuse_keep": [1, 200, true], "retrieval.rerank_keep": [1, 50, true],
  "retrieval.rerank_max_tokens": [32, 4096, true], "retrieval.min_score": [0, 1, false], "retrieval.context_tokens": [256, 65536, true],
  "retrieval.ef_search": [10, 1000, true], "retrieval.follow_up_words": [0, 100, true], "retrieval.ts_config": ["english", "simple"],
  "retrieval.query_instruction": "text",
  "api.reasoning_effort": "effort", "api.max_tokens": [16, 131072, true],
};

class BadRequest extends Error {}

/** The model-dependent rules (server/store/settings.cpp check_leaf with the served profile). */
function ruleFor(path: string, p: Profile): Leaf | undefined {
  if (path === "context_mode" || path === "api.context_mode") return p.modes.map((m) => m.name);
  if (path === "kv_precision") return p.kv;
  if (path === "vision.max_image_tokens") return [1, p.imageMax, true];
  return LEAVES[path];
}

function checkLeaf(path: string, v: unknown, p: Profile) {
  const rule = ruleFor(path, p);
  if (!rule) return;
  if (Array.isArray(rule) && typeof rule[0] === "number") {
    const [lo, hi, int] = rule as [number, number, boolean];
    if (int && !Number.isInteger(v)) throw new BadRequest(`${path}: must be an integer`);
    if (typeof v !== "number" || !Number.isFinite(v) || v < lo || v > hi) throw new BadRequest(`${path}: must be in [${lo}, ${hi}]`);
  } else if (Array.isArray(rule)) {
    if (!(rule as string[]).includes(v as string)) throw new BadRequest(`${path}: must be ${(rule as string[]).join(", ")}`);
  } else if (rule === "url") {
    const s = String(v);
    if (!/^(https:\/\/|http:\/\/127\.0\.0\.1|http:\/\/localhost)/.test(s)) throw new BadRequest(`${path}: must be an https:// URL (or http://127.0.0.1 for tests)`);
  } else if (rule === "text") {
    if (String(v).length > 1000) throw new BadRequest(`${path}: at most 1000 bytes`);
  } else if (rule === "effort") {
    const ok = (typeof v === "string" && p.efforts.includes(v)) || (p.numeric && typeof v === "number" && v >= 0 && v <= 0.99);
    if (!ok) throw new BadRequest(`${path}: must be ${p.efforts.join(", ")}${p.numeric ? " or a number in [0, 0.99]" : ""}`);
  }
}

/** Validates a patch against the current settings' shape, then merges it into a copy. */
export function mergeSettings(cur: Json, patch: unknown, prefix = "", profile: Profile = PROFILES[INKLING]): Json {
  if (!isObj(patch)) throw new BadRequest(`${prefix || "settings"}: must be an object`);
  const out = clone(cur);
  for (const [k, val] of Object.entries(patch)) {
    const path = prefix ? `${prefix}.${k}` : k;
    if (path === "web_search.api_key") {
      if (typeof val !== "string") throw new BadRequest(`${path}: must be a string`);
      out.api_key_set = val !== "";
      continue;
    }
    if (path === "web_search.api_key_set") throw new BadRequest(`${path}: read-only`);
    if (!(k in cur)) throw new BadRequest(`${path}: unknown setting`);
    const have = cur[k];
    if (path === "drafter") {
      if (val !== null && typeof val !== "boolean") throw new BadRequest(`${path}: must be true, false or null`);
      out[k] = val;
    } else if (isObj(have)) {
      out[k] = mergeSettings(have, val, path, profile);
    } else {
      const want = typeof have;
      const effort = LEAVES[path] === "effort";
      if (!effort && typeof val !== want) throw new BadRequest(`${path}: must be ${want === "number" ? "a number" : `a ${want}`}`);
      checkLeaf(path, val, profile);
      out[k] = val;
    }
  }
  return out;
}

const SEED_PROMPTS = [
  {
    name: "persona",
    note: "first version: shorter, warmer",
    body: "You are Doli, a local assistant running entirely on the user's own computer.\nAnswer plainly and briefly.\nWhen you use the user's documents, cite them.\nSay so when you do not know.",
  },
  {
    name: "persona",
    note: "ask for numbers with units; prefer tables for comparisons",
    body: "You are Doli, a local assistant running entirely on the user's own computer.\nAnswer plainly and briefly.\nWhen you use the user's documents, cite them, and give numbers with their units.\nPrefer a small table when comparing more than two things.\nSay so when you do not know.",
  },
];

export function createControl(ctx: ControlCtx) {
  const { rest, speed, jsonBody, send, error, fixturesDir } = ctx;
  const profile = ctx.profile ?? PROFILES[INKLING];
  const q4 = profile.id === QWEN4;
  const later = (ms: number, f: () => void) => setTimeout(f, ms * speed);
  // The recorded Qwen4 set (fixtures/qwen4, test_fixtures_qwen4): real engine data for the
  // Qwen4-specific views; the chats, messages and runs stay the shared recorded set.
  const q4dir = path.join(fixturesDir, "qwen4");
  const q4rec = (name: string): Json | null =>
    q4 && existsSync(path.join(q4dir, "rest", name)) ? (JSON.parse(readFileSync(path.join(q4dir, "rest", name), "utf8")) as Json) : null;

  // --- System ---
  const system = rest("system.json");
  if (q4) {
    qwen4System(system);
    // After the recorded turns, so the drafter and cache statistics are real; else the first one.
    const real = q4rec("system-after.json") ?? q4rec("system.json");
    if (real) {
      // The engine's own status: placement plan, drafter and cache statistics, modes, layout.
      system.llm = { ...(real.llm as Json), mode: "256k", max_ctx: 262144 };
      const hello = ((system.engines as Record<string, Json>).llm!.hello ?? {}) as Json;
      const rl = real.llm as Json;
      Object.assign(hello, { models: rl.models, mode: "256k", max_ctx: 262144, drafter: rl.drafter, eos: rl.eos });
      if (Array.isArray(real.devices)) system.devices = real.devices;
    }
  }
  const engines = system.engines as Record<string, Json>;
  const llm = system.llm as Json;
  const started = Date.now();
  let jobSeq = 100;

  // --- Settings ---
  let settings = profileSettings(profile, rest("settings.json"));

  // --- Prompts ---
  const prompts: Json[] = [];
  let promptSeq = 1;
  for (const [i, p] of SEED_PROMPTS.entries()) {
    prompts.push({ id: promptSeq++, ...p, profile: null, active: i === SEED_PROMPTS.length - 1, created_at: new Date(Date.now() - (2 - i) * 86400e3).toISOString() });
  }

  // --- Runs ---
  // The recorded runs are Inkling's; serving Qwen4, the odd ones stand for Qwen4 runs (256k, its efforts).
  const runs: Json[] = (rest("runs.json").runs as Json[]).map((r) => {
    const x: Json = { ...clone(r), model_id: INKLING, source: "web", session_of: null, round: null, reasoning_tokens: null };
    if (q4 && (r.id as number) % 2 === 1) {
      const eff = x.reasoning_effort as string | null;
      Object.assign(x, { model_id: QWEN4, context_mode: "256k", plan_id: null, reasoning_effort: eff === "none" ? "off" : eff && !profile.efforts.includes(eff) ? "high" : eff });
    }
    if ((r.id as number) === 5) Object.assign(x, { source: "api", chat_id: null, session_of: 5, round: 1, reasoning_tokens: 41 });
    return x;
  });
  const detailTemplate = rest("run.json");
  let runSeq = Math.max(...runs.map((r) => r.id as number)) + 1;
  const replaysOf = new Map<number, number[]>();
  const v2Cache = new Map<number, ArrayBuffer>();
  const runDetail = (s: Json): Json => {
    const d = clone(detailTemplate);
    const t = d.timings as Json;
    if (s.ttft_ms != null) t.ttft_ms = s.ttft_ms;
    if (s.decode_tps != null) t.decode_tps = s.decode_tps;
    Object.assign(d, {
      id: s.id, chat_id: s.chat_id, kind: s.kind, replay_of: s.replay_of, engine_run_id: s.engine_run_id, plan_id: s.plan_id,
      context_mode: s.context_mode, reasoning_effort: s.reasoning_effort, stop_reason: s.stop_reason, prompt_tokens: s.prompt_tokens,
      output_tokens: s.output_tokens, reused_tokens: s.reused_tokens, frame_count: s.frame_count, error: s.error, created_at: s.created_at,
      trace_path: s.frame_count == null ? null : d.trace_path, message_id: s.kind === "chat" ? d.message_id : null,
      replays: replaysOf.get(s.id as number) ?? [], aggregates: s.has_aggregates ? (s.model_id === QWEN4 ? (q4rec("run.json")?.aggregates as Json | undefined) ?? qwen4Aggregates(d.aggregates as Json) : d.aggregates) : null,
      model_id: s.model_id ?? null, source: s.source ?? "web", session_of: s.session_of ?? null, round: s.round ?? null,
      session_runs: s.session_of == null ? 0 : runs.filter((x) => x.session_of === s.session_of).length,
    });
    if (s.reasoning_tokens != null) t.reasoning_tokens = s.reasoning_tokens;
    if (s.replay_result) t.replay = s.replay_result;
    return d;
  };
  const addRun = (fields: Json): Json => {
    const r: Json = {
      id: runSeq++, chat_id: null, kind: "chat", replay_of: null, engine_run_id: `mock-${Date.now()}`, engine_build: "",
      plan_id: llm && (llm.plan as Json) ? `${String(settings.context_mode)}-50b8902e` : null, context_mode: settings.context_mode,
      model_id: profile.id, source: "web", session_of: null, round: null, reasoning_tokens: null,
      stop_reason: "stop", prompt_tokens: 342, output_tokens: 236, reused_tokens: 0, reasoning_effort: "low",
      decode_tps: 70 + Math.random() * 4, ttft_ms: 300 + Math.random() * 60, frame_count: 236, error: null,
      created_at: now(), has_aggregates: true, ...fields,
    };
    runs.unshift(r);
    return r;
  };

  // An agent session over /v1 (V0): run 5 and two later rounds, which reuse most of the prompt.
  {
    const first = runs.find((r) => r.id === 5);
    if (first) {
      const at = runs.indexOf(first);
      for (const round of [2, 3]) {  // newest first, as the list is
        runs.splice(at, 0, {
          ...clone(first), id: runSeq++, round, created_at: new Date(Date.parse(first.created_at as string) + round * 4000).toISOString(),
          prompt_tokens: (first.prompt_tokens as number) + round * 400, reused_tokens: (first.prompt_tokens as number) + (round - 1) * 400,
          ttft_ms: 420 + round * 30, has_aggregates: false, frame_count: null,
        });
      }
    }
  }

  // --- Evaluation ---
  const evals = rest("evals.json");
  const set = evals.set as Json;
  const cases = set.cases as Json[];
  const evalRuns: Json[] = [];
  const evalResults = new Map<number, Json[]>();
  let evalSeq = 1;
  let status: Json = { running: false, run_id: null };
  let cancelling = false;

  const summarize = (results: Json[], config: Json): Json => {
    const cats: Record<string, { passed: number; total: number; rate: number }> = {};
    for (const r of results) {
      const c = (cats[r.category as string] ??= { passed: 0, total: 0, rate: 0 });
      c.total++;
      c.passed += r.passed ? 1 : 0;
      c.rate = c.passed / c.total;
    }
    const passed = results.filter((r) => r.passed).length;
    const mean = (k: string) => {
      const v = results.map((r) => (r.details as Json)[k]).filter((x): x is number => typeof x === "number");
      return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null;
    };
    const calls = results.reduce((n, r) => n + ((r.details as Json).tool_calls as number), 0);
    return {
      config, categories: cats, passed, total: results.length, rate: results.length ? passed / results.length : 0, skipped: 0,
      citation_precision: mean("citation_precision"), expected_cited_rate: mean("citation_precision"),
      tool_calls: { calls, errors: 0, grammar_violations: 0, validity: calls ? 1 : null },
      ttft_ms_mean: mean("ttft_ms"), decode_tps_mean: mean("decode_tps"),
    };
  };

  // Deterministic per case and configuration, so two runs of one config agree.
  const outcome = (name: string, cfg: Json) => {
    let h = 2166136261;
    for (const ch of `${name}|${cfg.kv_precision ?? "auto"}|${cfg.context_mode ?? ""}`) h = Math.imul(h ^ ch.charCodeAt(0), 16777619);
    return ((h >>> 0) % 100) / 100;
  };

  function startEval(req: Json): number {
    const id = evalSeq++;
    const pick = cases.filter(
      (c) => (!(req.cases as string[] | undefined)?.length || (req.cases as string[]).includes(c.name as string)) &&
        (!(req.categories as string[] | undefined)?.length || (req.categories as string[]).includes(c.category as string)),
    );
    const configs = (req.configs as Json[] | undefined)?.length ? (req.configs as Json[]) : [{}];
    const run: Json = { id, status: "running", request: req, set_version: set.version, summary: {}, error: null, started_at: now(), finished_at: null };
    evalRuns.unshift(run);
    evalResults.set(id, []);
    const total = pick.length * configs.length;
    let done = 0;
    let ci = 0;
    let k = 0;
    const per: Json[] = [];
    status = { running: true, run_id: id, config: 0, case: pick[0]?.name ?? "", done: 0, total };
    cancelling = false;
    const finish = (st: string) => {
      run.status = st;
      run.finished_at = now();
      status = { running: false, run_id: null };
    };
    const step = () => {
      if (cancelling) return finish("cancelled");
      if (ci >= configs.length) return finish("done");
      const c = pick[k]!;
      const cfg = { kv_precision: "auto", ...configs[ci], index: ci, global_kv: llm.global_kv ?? "f16", prompt_versions: { persona: activeId("persona"), tools: null, summary: null } };
      const x = outcome(c.name as string, cfg);
      const passed = x > 0.18;
      const r = addRun({ kind: "eval", chat_id: null, output_tokens: 80 + Math.round(x * 400) });
      const tools = c.category === "tool_use" && c.name !== "tool_none_arithmetic" ? [c.name === "tool_outline_warranty" ? "doc_outline" : c.name === "tool_grep_bayside" ? "doc_grep" : "table_query"] : [];
      evalResults.get(id)!.push({
        case: c.name, category: c.category, config: cfg, passed, score: passed ? 1 : Math.round(x * 100) / 100,
        answer: passed ? `Mock answer to "${c.question as string}" [1].` : "I could not find that in the documents.",
        details: {
          checks: [{ check: "completed", ok: true }, { check: "contains", ok: passed, ...(passed ? {} : { detail: "expected text not found" }) }],
          tools, tool_calls: tools.length, citations: c.project ? [{ n: 1, path: "handbook/service-menu.md" }] : [],
          citation_precision: c.project ? (passed ? 1 : 0.5) : null, ttft_ms: r.ttft_ms, decode_tps: r.decode_tps,
          total_ms: 1500 + x * 4000, chat_id: null, stop_reason: "stop", prompt_tokens: r.prompt_tokens, rounds: tools.length + 1,
        },
        engine_build: "", prompt_version_id: activeId("persona"), run_id: r.id, created_at: now(),
      });
      done++;
      k++;
      if (k >= pick.length) {
        per.push(summarize(evalResults.get(id)!.filter((x) => (x.config as Json).index === ci), { ...configs[ci], global_kv: llm.global_kv ?? "f16", context_mode: configs[ci]!.context_mode ?? settings.context_mode }));
        run.summary = { configs: clone(per) };
        k = 0;
        ci++;
      }
      status = { running: true, run_id: id, config: Math.min(ci, configs.length - 1), case: pick[k]?.name ?? "", done, total };
      later(400, step);
    };
    if (!pick.length) {
      run.status = "done";
      run.summary = { configs: [] };
      run.finished_at = now();
      status = { running: false, run_id: null };
    } else later(400, step);
    return id;
  }

  const activeId = (name: string) => (prompts.find((p) => p.name === name && p.active)?.id as number | undefined) ?? null;

  const routes: Route[] = [
    ["GET", /^\/api\/system$/, (_q, res) => {
      const s = clone(system);
      (s.server as Json).uptime_s = (Date.now() - started) / 1000;
      // The engine's mode (an agent request may have switched it above the chats' default), as the server reports it.
      s.context_mode = (llm.mode as string | undefined) ?? settings.context_mode;
      s.model = modelInfo(profile, settings.context_mode as string);
      s.storage = {
        runs_dir: "/home/doli/.local/state/doli/runs", runs_bytes: 1_843_200_000, run_dirs: 912, retention_days: 7,
        database_bytes: 96_468_992, measured_at: new Date(started).toISOString(),
        last_sweep: { at: new Date(started).toISOString(), expired: 37, orphans: 2, bytes: 81_264_640 },
      };
      send(res, 200, s);
    }],
    ["POST", /^\/api\/system\/engine\/restart$/, async (req, res) => {
      const b = await jsonBody(req);
      const role = (b.role as string | undefined) ?? "llm";
      if (role !== "llm" && role !== "aux") return error(res, 400, "bad_request", "role: llm or aux");
      const e = engines[role]!;
      const t0 = Date.now();
      e.state = "stopping";
      later(300, () => (e.state = "starting"));
      later(1500, () => {
        e.state = "ready";
        e.pid = (e.pid as number) + 7;
        e.starts = (e.starts as number) + 1;
        e.ready_for_s = 0;
        if (b.now || role === "aux") send(res, 200, { ok: true, ...clone(e) });
        else send(res, 200, { ok: true, state: "ready", pid: e.pid, restart_ms: Date.now() - t0 });
      });
    }],
    // The OpenAI-compatible endpoint, enough for the interface (docs/contracts/openai.md): a
    // non-streamed answer. Like the server, it switches the engine up to the agents' mode
    // (settings api.context_mode) without changing the chats' default, and records an api run.
    ["POST", /^\/v1\/chat\/completions$/, async (req, res) => {
      const b = await jsonBody(req);
      const msgs = (b.messages ?? []) as Json[];
      if (!msgs.length) return send(res, 400, { error: { message: "messages: required", type: "invalid_request_error", param: "messages", code: null } });
      const want = ((settings.api as Json | undefined)?.context_mode as string | undefined) ?? profile.modes.at(-1)!.name;
      const ctxOf = (n: string) => profile.modes.find((m) => m.name === n)?.max_ctx ?? 0;
      if (ctxOf(want) > ctxOf(llm.mode as string)) {
        llm.mode = want;
        llm.max_ctx = ctxOf(want);
        ((engines.llm!.hello ?? {}) as Json).mode = want;
      }
      const prompt = 40 + JSON.stringify(msgs).length / 4;
      const r = addRun({ kind: "chat", chat_id: null, source: "api", context_mode: llm.mode, prompt_tokens: Math.round(prompt), reused_tokens: 0,
        output_tokens: 12, reasoning_tokens: 0, round: 1 + msgs.filter((m) => m.role === "assistant").length, frame_count: null, has_aggregates: false });
      r.session_of = r.id;
      later(300, () => send(res, 200, {
        id: `chatcmpl-mock${String(r.id)}`, object: "chat.completion", created: Math.floor(Date.now() / 1000), model: profile.id,
        choices: [{ index: 0, message: { role: "assistant", content: "Hello from the mock." }, finish_reason: "stop" }],
        usage: { prompt_tokens: r.prompt_tokens, completion_tokens: 12, total_tokens: (r.prompt_tokens as number) + 12,
          prompt_tokens_details: { cached_tokens: 0 }, completion_tokens_details: { reasoning_tokens: 0 } },
      }));
    }],
    ["POST", /^\/api\/system\/context-mode$/, async (req, res) => {
      const b = await jsonBody(req);
      const mode = profile.modes.find((m) => m.name === b.mode);
      if (!mode) return error(res, 400, "bad_request", `mode: ${profile.modes.map((m) => m.name).join(", ")}`);
      const t0 = Date.now();
      const plan = llm.plan as Json | undefined;
      jobSeq++;
      later(2000, () => {
        settings = { ...settings, context_mode: b.mode, ...(b.drafter !== undefined ? { drafter: b.drafter } : {}) };
        llm.mode = b.mode;
        llm.max_ctx = mode.max_ctx;
        ((engines.llm!.hello ?? {}) as Json).mode = b.mode;
        // Qwen4's stage plan has no core to resize (the mock keeps its split).
        if (!plan || !plan.core) return send(res, 200, { ok: true, switch_ms: Date.now() - t0, type: null });
        plan.mode = b.mode;
        const core = plan.core as Json;
        core.kv_mib = { "32k": 889, "64k": 1778, "128k": 3556 }[b.mode as string];
        core.total_mib = (core.weights_mib as number) + (core.kv_mib as number) + (core.scratch_mib as number) + (core.head_mib as number);
        core.margin_mib = (core.free_mib as number) - (core.reserved_mib as number) - (core.total_mib as number);
        send(res, 200, { ok: true, switch_ms: Date.now() - t0, type: null });
      });
    }],

    ["GET", /^\/api\/settings$/, (_q, res) => send(res, 200, settings)],
    ["PUT", /^\/api\/settings$/, async (req, res) => {
      const b = await jsonBody(req);
      let next: Json;
      try {
        next = mergeSettings(settings, b, "", profile);
      } catch (e) {
        return error(res, 400, "bad_request", (e as Error).message);
      }
      const applied: unknown[] = [];
      const tel = (b.telemetry ?? {}) as Json;
      if (tel.live_fps !== undefined) applied.push("live_fps");
      if ((b.context_mode !== undefined && b.context_mode !== settings.context_mode) || (b.drafter !== undefined && b.drafter !== settings.drafter)) applied.push({ set_mode_job: ++jobSeq });
      if ((b.kv_precision !== undefined && b.kv_precision !== settings.kv_precision) || (tel.tier_b_every !== undefined && tel.tier_b_every !== (settings.telemetry as Json).tier_b_every)) applied.push({ restart_job: ++jobSeq });
      settings = next;
      send(res, 200, { ...settings, applied });
    }],

    ["GET", /^\/api\/prompts$/, (_q, res, _m, url) => {
      const name = url.searchParams.get("name") ?? "";
      const list = prompts
        .filter((p) => !name || p.name === name)
        .sort((a, b) => String(a.name).localeCompare(String(b.name)) || (b.id as number) - (a.id as number))
        .map((p) => ({ ...p, runs: p.active ? runs.filter((r) => r.kind === "chat" || r.kind === "eval").length : 0 }));
      send(res, 200, { prompts: list });
    }],
    ["POST", /^\/api\/prompts$/, async (req, res) => {
      const b = await jsonBody(req);
      for (const k of Object.keys(b)) if (!["name", "body", "note", "activate", "profile"].includes(k)) return error(res, 400, "bad_request", `${k}: unknown field`);
      if (b.profile !== undefined && b.profile !== null && !Object.keys(PROFILES).includes(b.profile as string)) return error(res, 400, "bad_request", "profile: unknown model profile");
      const vp = (b.profile as string | null | undefined) ?? null;
      if (typeof b.name !== "string" || !b.name || b.name.length > 100 || typeof b.body !== "string")
        return error(res, 400, "bad_request", "expected {name: non-empty string, body: string, note?: string, activate?: bool}");
      if (b.name === "tools") {
        let ok = false;
        try {
          const d = JSON.parse(b.body) as unknown;
          ok = isObj(d) && Object.values(d).every((v) => typeof v === "string");
        } catch {
          ok = false;
        }
        if (!ok) return error(res, 400, "bad_request", "a 'tools' prompt body is a JSON object of tool name to description");
      }
      if (b.activate) for (const p of prompts) if (p.name === b.name && (p.profile ?? null) === vp) p.active = false;
      const p: Json = { id: promptSeq++, name: b.name, body: b.body, profile: vp, active: !!b.activate, note: (b.note as string | undefined) ?? "", created_at: now() };
      prompts.push(p);
      send(res, 201, p);
    }],
    ["POST", /^\/api\/prompts\/(\d+)\/activate$/, (_q, res, m) => {
      const p = prompts.find((x) => x.id === Number(m[1]));
      if (!p) return error(res, 404, "not_found", "prompt version not found");
      for (const x of prompts) if (x.name === p.name && (x.profile ?? null) === (p.profile ?? null)) x.active = x === p;
      send(res, 200, p);
    }],

    ["GET", /^\/api\/evals$/, (_q, res) => send(res, 200, { set, status, runs: evalRuns.slice(0, 20) })],
    ["POST", /^\/api\/evals\/runs$/, async (req, res) => {
      const b = await jsonBody(req);
      if (status.running) return error(res, 409, "eval_running", `evaluation run ${String(status.run_id)} is running`);
      for (const k of Object.keys(b)) if (!["categories", "cases", "configs"].includes(k)) return error(res, 400, "bad_request", `unknown field ${k}`);
      const configs = (b.configs ?? []) as Json[];
      if (configs.length > 4) return error(res, 400, "bad_request", "configs: at most 4");
      for (const c of configs) {
        if (c.kv_precision !== undefined && !profile.kv.includes(c.kv_precision as string)) return error(res, 400, "bad_request", `configs.kv_precision: ${profile.kv.join(", ")}`);
        if (c.context_mode !== undefined && !profile.modes.some((m) => m.name === c.context_mode)) return error(res, 400, "bad_request", `configs.context_mode: ${profile.modes.map((m) => m.name).join(", ")}`);
      }
      for (const n of (b.cases ?? []) as string[]) if (!cases.some((c) => c.name === n)) return error(res, 400, "bad_request", `unknown case ${n}`);
      send(res, 202, { id: startEval(b) });
    }],
    ["GET", /^\/api\/evals\/runs\/(\d+)$/, (_q, res, m) => {
      const run = evalRuns.find((r) => r.id === Number(m[1]));
      if (!run) return error(res, 404, "not_found", "evaluation run not found");
      send(res, 200, { run, results: evalResults.get(run.id as number) ?? [] });
    }],
    ["POST", /^\/api\/evals\/runs\/(\d+)\/cancel$/, (_q, res, m) => {
      const run = evalRuns.find((r) => r.id === Number(m[1]));
      if (!run) return error(res, 404, "not_found", "evaluation run not found");
      if (run.status !== "running") return error(res, 409, "not_running", `evaluation run ${m[1]!} is not running`);
      cancelling = true;
      send(res, 202, { cancelling: true });
    }],

    ["GET", /^\/api\/runs$/, (_q, res, _m, url) => {
      const chat = url.searchParams.get("chat_id");
      const kind = url.searchParams.get("kind");
      const model = url.searchParams.get("model_id") ?? "";
      const source = url.searchParams.get("source") ?? "";
      const session = url.searchParams.get("session_of");
      const limit = Number(url.searchParams.get("limit") ?? 50);
      const offset = Number(url.searchParams.get("offset") ?? 0);
      const list = runs.filter((r) => (chat === null || r.chat_id === Number(chat)) && (kind === null || r.kind === kind) &&
        (!model || r.model_id === model) && (!source || r.source === source) && (session === null || r.session_of === Number(session)));
      send(res, 200, { runs: list.slice(offset, offset + limit).map(({ replay_result: _r, ...r }) => r) });
    }],
    ["GET", /^\/api\/runs\/(\d+)$/, (_q, res, m) => {
      const s = runs.find((r) => r.id === Number(m[1]));
      s ? send(res, 200, runDetail(s)) : error(res, 404, "not_found", "run not found");
    }],
    ["GET", /^\/api\/analytics\/coactivation$/, (_q, res, _m, url) => {
      // The recorded visit, relabelled for the visit asked for, so each layer and pass looks different.
      const rec = rest("analytics-coactivation.json");
      const q = url.searchParams;
      if (q4) {
        // Qwen4: one visit per layer, pass 0.
        const v = q.get("visit") ?? q.get("layer");
        const layer = Number(v);
        if (v === null || !(layer >= 0 && layer <= 39) || Number(q.get("pass") ?? 0) !== 0) return error(res, 400, "bad_request", "give visit or layer (0-39), pass 0");
        return send(res, 200, qwen4Coactivation(layer, Number(q.get("top") ?? 200)));
      }
      let visit: number;
      if (q.get("visit") !== null) visit = Number(q.get("visit"));
      else if (q.get("layer") !== null) {
        const layer = Number(q.get("layer")), pass = Number(q.get("pass") ?? 0);
        if ((layer >= 6 && layer <= 17) ? pass < 1 || pass > 3 : pass !== 0)
          return error(res, 400, "bad_request", "give visit (0-47), or layer (0-23) with pass (1-3 for layers 6-17, else 0)");
        visit = layer < 6 ? layer : layer < 18 ? 6 + (pass - 1) * 12 + (layer - 6) : layer + 24;
      } else return error(res, 400, "bad_request", "give visit, or layer with pass");
      if (!(visit >= 0 && visit <= 47)) return error(res, 400, "bad_request", "visit: 0-47");
      const shift = (visit * 37) % 128;
      const perm = (e: number) => (e * 5 + shift) % 128; // 5 is odd, so this is a permutation of 0..127
      const experts = new Array<number>(128).fill(0);
      (rec.experts as number[]).forEach((c, e) => (experts[perm(e)] = c));
      const top = Number(q.get("top") ?? 200);
      const layer = visit < 6 ? visit : visit < 42 ? 6 + ((visit - 6) % 12) : visit - 24;
      const pass = visit < 6 || visit >= 42 ? 0 : 1 + Math.floor((visit - 6) / 12);
      send(res, 200, { ...rec, visit, layer, pass, experts, pairs: (rec.pairs as number[][]).slice(0, top).map(([a, b, c]) => [perm(a!), perm(b!), c]) });
    }],
    ["GET", /^\/api\/runs\/(\d+)\/frames$/, (_q, res, m, url) => {
      const s = runs.find((r) => r.id === Number(m[1]));
      if (!s) return error(res, 404, "not_found", "run not found");
      if (s.frame_count == null) return error(res, 404, "no_trace", "the run has no trace file");
      if (s.model_id === QWEN4 && !existsSync(path.join(q4dir, "frames", "index.json"))) {
        const total = s.frame_count as number;
        const start = Math.max(0, Math.min(Number(url.searchParams.get("start") ?? 0), total));
        const count = Math.max(0, Math.min(Number(url.searchParams.get("count") ?? 16384), 16384, total - start));
        const all = v2Cache.get(s.id as number) ?? encodeV2Frames(total, { seed: s.id as number, pos0: 400 });
        v2Cache.set(s.id as number, all);
        res.writeHead(200, {
          "Content-Type": "application/octet-stream",
          "X-Frame-Size": "2000", "X-Frame-Start": String(start), "X-Frame-Count": String(count), "X-Frame-Total": String(total), "X-Frame-Version": "2",
        });
        return res.end(Buffer.from(all.slice(start * 2000, (start + count) * 2000)));
      }
      // The one recorded range (the model's), repeated to the run's length with positions renumbered.
      const fdir = path.join(s.model_id === QWEN4 ? q4dir : fixturesDir, "frames");
      const idx = JSON.parse(readFileSync(path.join(fdir, "index.json"), "utf8")) as Json;
      const bin = readFileSync(path.join(fdir, idx.file as string));
      const size = idx["x-frame-size"] as number;
      const have = bin.length / size;
      const total = s.frame_count as number;
      const start = Math.max(0, Math.min(Number(url.searchParams.get("start") ?? 0), total));
      const count = Math.max(0, Math.min(Number(url.searchParams.get("count") ?? 16384), 16384, total - start));
      const pos0 = Number(new DataView(bin.buffer, bin.byteOffset).getBigInt64(8, true));
      const out = Buffer.alloc(count * size);
      for (let i = 0; i < count; i++) {
        const k = (start + i) % have;
        bin.copy(out, i * size, k * size, (k + 1) * size);
        const pos = pos0 + start + i;
        out.writeBigInt64LE(BigInt(pos), i * size + 8);
        out.writeBigInt64LE(BigInt(pos + 1), i * size + 1992);
      }
      res.writeHead(200, {
        "Content-Type": "application/octet-stream",
        "X-Frame-Size": String(size), "X-Frame-Start": String(start), "X-Frame-Count": String(count),
        "X-Frame-Total": String(total), "X-Frame-Version": String(idx["x-frame-version"]),
      });
      res.end(out);
    }],
    ["POST", /^\/api\/runs\/(\d+)\/replay$/, (_q, res, m) => {
      const s = runs.find((r) => r.id === Number(m[1]));
      if (!s) return error(res, 404, "not_found", "run not found");
      if (s.stop_reason === "cancelled") return error(res, 409, "cancelled", "the run was cancelled; its output is incomplete");
      if (s.kind === "replay" || s.kind === "summary") return error(res, 409, "not_replayable", `a ${s.kind as string} run cannot be replayed`);
      if (s.context_mode && s.context_mode !== settings.context_mode)
        return error(res, 409, "mode_mismatch", `the run used ${s.context_mode as string}; the engine is in ${settings.context_mode as string}`);
      later(1500, () => {
        const n = (s.output_tokens as number) ?? 0;
        const result = { match: true, first_mismatch: null, original_tokens: n, replay_tokens: n, exact_expected: (s.reused_tokens ?? 0) === 0, stop_reason: s.stop_reason };
        const r = addRun({ kind: "replay", replay_of: s.id, chat_id: null, output_tokens: n, prompt_tokens: s.prompt_tokens, reasoning_effort: s.reasoning_effort, replay_result: result });
        replaysOf.set(s.id as number, [...(replaysOf.get(s.id as number) ?? []), r.id as number]);
        send(res, 200, { ok: true, ...result, run_id: r.id, replay_of: s.id, timings: (detailTemplate.timings as Json) });
      });
    }],
  ];

  return { routes, addRun, settings: () => settings, profile };
}
