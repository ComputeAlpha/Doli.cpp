// A typed client over the generated contract types (src/schema.d.ts, from
// ../openapi.yaml). Every path, method, parameter, body and response is
// checked by the compiler; a field the contract lacks does not type-check.
// The Phase 3 frontend can start from this.

import type { components, operations, paths } from "./schema";

export type Schemas = components["schemas"];

type Method = "get" | "post" | "put" | "patch" | "delete";
type Op<P extends keyof paths, M extends Method> = paths[P][M] extends infer O
  ? O extends { responses: unknown }
    ? O
    : never
  : never;

type JsonBody<O> = O extends { requestBody?: { content: { "application/json": infer B } } } ? B : never;
type PathParams<O> = O extends { parameters: { path: infer P } } ? (P extends undefined ? never : P) : never;
type QueryParams<O> = O extends { parameters: { query?: infer Q } } ? Q : never;
type Success<O> = O extends { responses: infer R }
  ? {
      [S in keyof R]: S extends 200 | 201 | 202
        ? R[S] extends { content: { "application/json": infer B } }
          ? B
          : never
        : S extends 204
          ? undefined
          : never;
    }[keyof R]
  : never;

export class ApiError extends Error {
  constructor(
    readonly status: number,
    readonly body: Schemas["Error"] | undefined,
  ) {
    super(body ? `${body.error.code}: ${body.error.message}` : `HTTP ${status}`);
  }
}

export interface RequestOptions<O> {
  path?: PathParams<O>;
  query?: QueryParams<O>;
  body?: JsonBody<O>;
  signal?: AbortSignal;
}

function fill(template: string, params: Record<string, unknown> | undefined): string {
  return template.replace(/\{(\w+)\}/g, (_, k: string) => encodeURIComponent(String(params?.[k])));
}

export class DoliClient {
  constructor(readonly base = "") {}

  async call<P extends keyof paths, M extends Method & keyof paths[P]>(
    method: M,
    path: P,
    opts: RequestOptions<Op<P, M>> = {},
  ): Promise<Success<Op<P, M>>> {
    let url = this.base + fill(path as string, opts.path as Record<string, unknown> | undefined);
    if (opts.query) {
      const q = new URLSearchParams();
      for (const [k, v] of Object.entries(opts.query as Record<string, unknown>))
        if (v !== undefined && v !== null) q.set(k, String(v));
      const qs = q.toString();
      if (qs) url += "?" + qs;
    }
    const init: RequestInit = { method: method.toUpperCase() };
    if (opts.signal) init.signal = opts.signal;
    if (opts.body !== undefined) {
      init.headers = { "Content-Type": "application/json" };
      init.body = JSON.stringify(opts.body);
    }
    const r = await fetch(url, init);
    if (r.status === 204) return undefined as Success<Op<P, M>>;
    const text = await r.text();
    const json = text ? (JSON.parse(text) as unknown) : undefined;
    if (!r.ok) throw new ApiError(r.status, json as Schemas["Error"] | undefined);
    return json as Success<Op<P, M>>;
  }
}

// --- Server-sent events -----------------------------------------------------------------

/** The chat stream's events (docs/contracts/sse.md), as a discriminated union. */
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

/** Parses an SSE byte stream into {event, data} pairs; comment lines (keep-alives) are skipped. */
export async function* readEvents<E extends { event: string; data: unknown }>(
  body: ReadableStream<Uint8Array>,
): AsyncGenerator<E> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buf += decoder.decode(value, { stream: true });
    let end: number;
    while ((end = buf.indexOf("\n\n")) >= 0) {
      const block = buf.slice(0, end);
      buf = buf.slice(end + 2);
      let event = "message";
      let data = "";
      for (const line of block.split("\n")) {
        if (line.startsWith("event: ")) event = line.slice(7);
        else if (line.startsWith("data: ")) data += line.slice(6);
      }
      if (data) yield { event, data: JSON.parse(data) } as E;
    }
  }
}

/** POST /api/chats/{id}/messages: the turn's events until done or error. Aborting cancels the turn. */
export async function* sendMessage(
  base: string,
  chatId: number,
  body: Schemas["NewMessage"],
  signal?: AbortSignal,
): AsyncGenerator<ChatEvent> {
  const init: RequestInit = { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  if (signal) init.signal = signal;
  const r = await fetch(`${base}/api/chats/${chatId}/messages`, init);
  if (!r.ok || !r.body) throw new ApiError(r.status, (await r.json().catch(() => undefined)) as Schemas["Error"]);
  for await (const e of readEvents<ChatEvent>(r.body)) {
    yield e;
    if (e.event === "done" || e.event === "error") return;
  }
}

export type { operations };
