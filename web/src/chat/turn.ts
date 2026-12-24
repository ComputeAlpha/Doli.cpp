// The view model of a chat turn, built the same way from the stored
// messages (GET /api/chats/{id}/messages) and from the live event stream
// (sse.md), so both render through the same components.

import type { Schemas } from "../api/client";
import type { ChatEvent } from "../api/sse";

type Passage = Schemas["Passage"];
type Message = Schemas["Message"];
type EvStatus = Schemas["EvStatus"];

export interface ToolResult {
  ok: boolean;
  content: string;
  data: unknown;
  error: string | null;
  ms: number;
  tokens: number;
}

export interface ToolCard {
  id: string;
  name: string;
  arguments: unknown;
  valid: boolean;
  raw?: string | undefined;
  round: number;
  /** The automatic retrieval before round 1 (round 0). */
  auto: boolean;
  running: boolean;
  result?: ToolResult | undefined;
}

export interface Round {
  round: number;
  reasoning: string;
  answer: string;
  tools: ToolCard[];
}

export type TurnStatus = "streaming" | "complete" | "cancelled" | "error";

export interface TurnView {
  /** The user message id, or a local key while it is not known. */
  key: string;
  user: { id: number | null; content: string; images: Schemas["Image"][]; localImages?: string[] | undefined };
  rounds: Round[];
  /** Every passage made citable during the turn, by citation id. */
  passages: Record<string, Passage>;
  /** The passages the final answer cites (done.citations / Message.citations). */
  cited: Passage[];
  status: TurnStatus;
  error?: { code: string; message: string } | undefined;
  stopReason?: Schemas["EvDone"]["stop_reason"] | undefined;
  /** The last status event while streaming. */
  phase?: EvStatus | undefined;
  queue?: Schemas["EvQueue"] | undefined;
  retrieval?: EvStatus | undefined;
  stats?: Schemas["EvStats"] | undefined;
  runIds: number[];
  /** The model profile that wrote the answer (assistant messages' model_id). */
  modelId?: string | null | undefined;
  /** Pieces of text decoded so far (reasoning + answer), for a live rate. */
  pieces: number;
  generatingSince?: number | undefined;
}

export interface SummaryView {
  key: string;
  id: number;
  content: string;
  through: number | null;
}

export type HistoryItem = { kind: "turn"; turn: TurnView } | { kind: "summary"; summary: SummaryView };

export function emptyTurn(key: string, content: string, localImages?: string[]): TurnView {
  return {
    key,
    user: { id: null, content, images: [], localImages },
    rounds: [],
    passages: {},
    cited: [],
    status: "streaming",
    runIds: [],
    pieces: 0,
  };
}

function roundOf(t: TurnView, r: number): Round {
  let round = t.rounds.find((x) => x.round === r);
  if (!round) {
    round = { round: r, reasoning: "", answer: "", tools: [] };
    t.rounds.push(round);
    t.rounds.sort((a, b) => a.round - b.round);
  }
  return round;
}

function currentRound(t: TurnView): number {
  const p = t.phase;
  if (p && typeof p.round === "number") return p.round;
  const last = t.rounds.at(-1);
  return last && last.round > 0 ? last.round : 1;
}

function findTool(t: TurnView, id: string, round: number): ToolCard | undefined {
  return t.rounds.find((r) => r.round === round)?.tools.find((c) => c.id === id);
}

/** Applies one stream event. Returns a new object (shallowly copied) for React. */
export function applyEvent(prev: TurnView, e: ChatEvent, now = Date.now()): TurnView {
  const t: TurnView = { ...prev, rounds: prev.rounds.map((r) => ({ ...r, tools: r.tools.map((c) => ({ ...c })) })), passages: { ...prev.passages } };
  switch (e.event) {
    case "queue":
      t.queue = e.data;
      break;
    case "status": {
      t.phase = e.data;
      const s = e.data.state;
      if (s === "retrieved" || s === "retrieval_failed") t.retrieval = e.data;
      if (s === "generating" && t.generatingSince === undefined) t.generatingSince = now;
      if (s === "round" || s === "prefill" || s === "generating") roundOf(t, currentRound(t));
      if (s === "tool" && e.data.id) {
        const c = findTool(t, e.data.id, e.data.round ?? currentRound(t));
        if (c) c.running = true;
      }
      break;
    }
    case "reasoning":
      roundOf(t, currentRound(t)).reasoning += e.data.text;
      t.pieces++;
      break;
    case "token":
      roundOf(t, currentRound(t)).answer += e.data.text;
      t.pieces++;
      break;
    case "tool_call": {
      const d = e.data;
      roundOf(t, d.round).tools.push({
        id: d.id, name: d.name, arguments: d.arguments, valid: d.valid, raw: d.raw, round: d.round, auto: d.round === 0, running: d.round === 0,
      });
      break;
    }
    case "tool_result": {
      const d = e.data;
      let c = findTool(t, d.id, d.round);
      if (!c) {
        // A result whose call was not seen (should not happen); show it anyway.
        c = { id: d.id, name: d.name, arguments: null, valid: true, round: d.round, auto: d.round === 0, running: false };
        roundOf(t, d.round).tools.push(c);
      }
      c.running = false;
      c.result = { ok: d.ok, content: d.content, data: d.data, error: d.error, ms: d.ms, tokens: d.tokens };
      break;
    }
    case "citation":
      t.passages[e.data.id] = e.data;
      break;
    case "stats":
      t.stats = e.data;
      break;
    case "done":
      t.status = e.data.stop_reason === "cancelled" ? "cancelled" : "complete";
      t.stopReason = e.data.stop_reason;
      t.cited = e.data.citations ?? [];
      for (const p of t.cited) t.passages[p.id] ??= p;
      t.runIds = e.data.run_ids ?? (e.data.run_id !== null ? [e.data.run_id] : []);
      t.user = { ...t.user, id: e.data.user_message_id };
      t.phase = undefined;
      break;
    case "error":
      t.status = "error";
      t.error = { code: e.data.code, message: e.data.message };
      t.user = { ...t.user, id: e.data.user_message_id };
      t.phase = undefined;
      break;
  }
  for (const r of t.rounds) if (t.status !== "streaming") for (const c of r.tools) c.running = false;
  return t;
}

/** Passages carried in a tool result's structured data (rag_search: a SearchResult). */
function passagesIn(data: unknown): Passage[] {
  if (!data || typeof data !== "object") return [];
  const p = (data as { passages?: unknown }).passages;
  return Array.isArray(p) ? (p as Passage[]).filter((x) => x && typeof x.id === "string") : [];
}

/** Groups stored messages into turns and pinned summaries, in order. */
export function fromMessages(messages: Message[]): HistoryItem[] {
  const items: HistoryItem[] = [];
  const turns = new Map<number, TurnView>();
  for (const m of messages) {
    if (m.role === "user") {
      const t: TurnView = {
        key: `u${m.id}`,
        user: { id: m.id, content: m.content, images: m.images },
        rounds: [], passages: {}, cited: [], status: "complete", runIds: [], pieces: 0,
      };
      turns.set(m.id, t);
      items.push({ kind: "turn", turn: t });
      continue;
    }
    if (m.pinned) {
      items.push({ kind: "summary", summary: { key: `s${m.id}`, id: m.id, content: m.content, through: m.summary_through } });
      continue;
    }
    const t = m.turn_of !== null ? turns.get(m.turn_of) : undefined;
    if (!t) continue; // system messages and orphans are not shown
    const r = roundOf(t, m.round ?? 1);
    if (m.role === "assistant") {
      r.reasoning += m.reasoning ?? "";
      r.answer += m.content;
      for (const c of m.tool_calls ?? [])
        r.tools.push({ id: c.id, name: c.name, arguments: c.arguments, valid: c.valid, raw: c.raw, round: r.round, auto: r.round === 0, running: false });
      if (m.run_id !== null) t.runIds.push(m.run_id);
      if (m.model_id) t.modelId = m.model_id;
      if (m.status !== "complete") {
        t.status = m.status;
        if (m.status === "cancelled") t.stopReason = "cancelled";
        if (m.status === "error") t.error = { code: "error", message: m.error ?? "The turn failed" };
      }
      if (m.citations?.length) {
        t.cited = m.citations;
        for (const p of m.citations) t.passages[p.id] ??= p;
      }
    } else if (m.role === "tool" && m.tool_result) {
      const c = r.tools.find((x) => x.id === m.tool_call_id);
      const res = m.tool_result;
      const result: ToolResult = { ok: res.ok, content: m.content, data: res.data, error: res.error, ms: res.ms, tokens: res.tokens };
      if (c) c.result = result;
      else
        r.tools.push({
          id: m.tool_call_id ?? `t${m.id}`, name: m.tool_name ?? "tool", arguments: res.arguments, valid: true,
          round: r.round, auto: res.auto ?? r.round === 0, running: false, result,
        });
      for (const p of passagesIn(res.data)) t.passages[p.id] ??= p;
    }
  }
  return items;
}

/** The answer shown for a turn: the last round's text (sse.md: earlier rounds usually end in tool calls). */
export function finalAnswer(t: TurnView): string {
  for (let i = t.rounds.length - 1; i >= 0; i--) {
    const a = t.rounds[i]!.answer;
    if (a.trim()) return a;
  }
  return "";
}

/** A short human description of a status event, for the progress line. */
export function describePhase(t: TurnView): string | null {
  if (t.status !== "streaming") return null;
  const p = t.phase;
  if (!p) {
    if (t.queue) return t.queue.position > 0 ? `Queued: position ${t.queue.position} of ${t.queue.waiting}` : "Starting";
    return "Sending";
  }
  switch (p.state) {
    case "waiting_for_engine": return `Waiting for the engine (${p.engine ?? "starting"})`;
    case "switching_mode": return `Switching context mode ${p.from ?? ""} → ${p.to ?? ""}`;
    case "retrieving": return "Searching the project's documents";
    case "retrieved": return t.queue && t.queue.position > 0 ? `Queued: position ${t.queue.position}` : "Retrieved passages";
    case "retrieval_failed": return "Retrieval failed; answering without it";
    case "summarising": return `Summarising ${p.messages ?? ""} earlier messages`;
    case "summarised": return "History summarised";
    case "prompt": return "Building the prompt";
    case "round": return `Round ${p.round}`;
    case "prefill": return `Reading ${fmtInt(p.prompt_tokens)} prompt tokens${p.image_tokens ? ` (${fmtInt(p.image_tokens)} from images)` : ""}`;
    case "generating": return "Generating";
    case "tool": return `Running ${p.name ?? "a tool"}`;
    case "saving": return "Saving";
    default: return String(p.state);
  }
}

/** Processing states that use the spectrum (frontend.md §5 rule 8). */
export function isProcessing(t: TurnView): boolean {
  if (t.status !== "streaming") return false;
  const s = t.phase?.state;
  return s === undefined || ["waiting_for_engine", "switching_mode", "retrieving", "summarising", "prefill", "tool", "prompt", "round"].includes(s);
}

export { fmtInt, fmtMs } from "../format";
import { fmtInt } from "../format";

/** Fallback mode sizes when the served model's modes are not known yet (api/model.ts modeCtx). */
export const CONTEXT_TOKENS: Record<string, number> = { "32k": 32_768, "64k": 65_536, "128k": 131_072, "256k": 262_144, "1m": 1_048_576 };
