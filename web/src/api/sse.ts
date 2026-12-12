// Server-sent event streams (docs/contracts/sse.md, frontend.md §5).
// The chat turn is a POST, so it is read with fetch, not EventSource.

import { ApiError, errorFrom, type Schemas } from "./client";

export type ChatEvent =
  | { event: "queue"; data: Schemas["EvQueue"] }
  | { event: "status"; data: Schemas["EvStatus"] }
  | { event: "reasoning"; data: Schemas["EvText"] }
  | { event: "token"; data: Schemas["EvText"] }
  | { event: "tool_call"; data: Schemas["EvToolCall"] }
  | { event: "tool_result"; data: Schemas["EvToolResult"] }
  | { event: "citation"; data: Schemas["Passage"] }
  | { event: "stats"; data: Schemas["EvStats"] }
  | { event: "done"; data: Schemas["EvDone"] }
  | { event: "error"; data: Schemas["EvError"] };

export type LiveEvent = { event: "stats"; data: Schemas["LiveStats"] } | { event: "frame"; data: Schemas["LiveFrame"] };

/** Any event, including names this build does not know (they must be ignored, not fail). */
export interface RawEvent {
  event: string;
  data: unknown;
}

/**
 * Splits an SSE text stream into events. Handles CRLF, multi-line `data:`,
 * comment lines (keep-alives) and frames split across chunks.
 */
export async function* readEvents(body: ReadableStream<Uint8Array>): AsyncGenerator<RawEvent> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) {
        buf += decoder.decode();
        if (buf.trim()) {
          const e = parseBlock(buf);
          if (e) yield e;
        }
        return;
      }
      buf += decoder.decode(value, { stream: true }).replace(/\r\n?/g, "\n");
      let end: number;
      while ((end = buf.indexOf("\n\n")) >= 0) {
        const block = buf.slice(0, end);
        buf = buf.slice(end + 2);
        const e = parseBlock(block);
        if (e) yield e;
      }
    }
  } finally {
    reader.releaseLock();
  }
}

function parseBlock(block: string): RawEvent | null {
  let event = "message";
  const data: string[] = [];
  for (const line of block.split("\n")) {
    if (line === "" || line.startsWith(":")) continue;
    const colon = line.indexOf(":");
    const field = colon < 0 ? line : line.slice(0, colon);
    let value = colon < 0 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "event") event = value;
    else if (field === "data") data.push(value);
  }
  if (data.length === 0) return null;
  return { event, data: JSON.parse(data.join("\n")) as unknown };
}

const CHAT_EVENTS = new Set([
  "queue", "status", "reasoning", "token", "tool_call", "tool_result", "citation", "stats", "done", "error",
]);

export function isChatEvent(e: RawEvent): e is ChatEvent {
  return CHAT_EVENTS.has(e.event);
}

export interface TurnStream {
  jobId: number | null;
  userMessageId: number | null;
  events: AsyncGenerator<ChatEvent>;
}

/**
 * POST /api/chats/{id}/messages. Rejects with ApiError before the stream
 * starts (409 chat_busy, 400, 404, 503). Aborting `signal` cancels the turn
 * on the server, so only abort on an explicit cancel.
 */
export async function sendMessage(
  chatId: number,
  body: Schemas["NewMessage"] | FormData,
  signal?: AbortSignal,
): Promise<TurnStream> {
  const init: RequestInit = { method: "POST", headers: { Accept: "text/event-stream" } };
  if (body instanceof FormData) init.body = body;
  else {
    init.headers = { ...init.headers, "Content-Type": "application/json" };
    init.body = JSON.stringify(body);
  }
  if (signal) init.signal = signal;
  const r = await fetch(`/api/chats/${chatId}/messages`, init);
  if (!r.ok) throw await errorFrom(r);
  if (!r.body) throw new ApiError(r.status, undefined);
  const num = (h: string) => {
    const v = r.headers.get(h);
    return v === null ? null : Number(v);
  };
  const stream = r.body;
  async function* events(): AsyncGenerator<ChatEvent> {
    for await (const e of readEvents(stream)) {
      if (!isChatEvent(e)) continue;
      yield e;
      if (e.event === "done" || e.event === "error") return;
    }
  }
  return { jobId: num("X-Job-Id"), userMessageId: num("X-User-Message-Id"), events: events() };
}
