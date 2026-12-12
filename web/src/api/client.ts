// Typed access to the Doli API. Every path, method, parameter, body and
// response is typed from schema.d.ts (generated from
// docs/contracts/openapi.yaml by `npm run gen:api`). Requests are always
// same-origin: in development Vite proxies /api (docs/contracts/frontend.md §2).

import type { components, paths } from "./schema";

export type Schemas = components["schemas"];

type Method = "get" | "post" | "put" | "patch" | "delete";
export type Op<P extends keyof paths, M extends Method> = paths[P][M] extends infer O
  ? O extends { responses: unknown }
    ? O
    : never
  : never;

type JsonBody<O> = O extends { requestBody?: { content: { "application/json": infer B } } } ? B : never;
type PathParams<O> = O extends { parameters: { path: infer P } } ? (P extends undefined ? never : P) : never;
type QueryParams<O> = O extends { parameters: { query?: infer Q } } ? Q : never;
export type Success<O> = O extends { responses: infer R }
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

/** Messages for answers without an error body (the HTTP layer's own refusals, a proxy's pages). */
const FALLBACK: Record<number, string> = {
  413: "The request is larger than the server accepts (64 MiB).",
  502: "The server cannot be reached (bad gateway).",
  503: "The server is unavailable.",
  504: "The server took too long to answer.",
};

/** A 4xx/5xx answer. Branch on `code`, never on the message (frontend.md §3). */
export class ApiError extends Error {
  readonly code: string;
  constructor(
    readonly status: number,
    readonly body: Schemas["Error"] | undefined,
  ) {
    super(body ? body.error.message : (FALLBACK[status] ?? `HTTP ${status}`));
    this.code = body?.error.code ?? (status === 0 ? "network" : `http_${status}`);
  }
}

export interface RequestOptions<O> {
  path?: PathParams<O>;
  query?: QueryParams<O>;
  body?: JsonBody<O>;
  /** Sent as multipart/form-data instead of `body`. */
  form?: FormData;
  signal?: AbortSignal;
}

function fill(template: string, params: Record<string, unknown> | undefined): string {
  return template.replace(/\{(\w+)\}/g, (_, k: string) => encodeURIComponent(String(params?.[k])));
}

export function buildUrl(path: string, pathParams?: Record<string, unknown>, query?: Record<string, unknown>): string {
  let url = fill(path, pathParams);
  if (query) {
    const q = new URLSearchParams();
    for (const [k, v] of Object.entries(query)) if (v !== undefined && v !== null) q.set(k, String(v));
    const qs = q.toString();
    if (qs) url += "?" + qs;
  }
  return url;
}

/** Reads an error body if there is one; tolerates non-JSON (e.g. a proxy's 502 page). */
export async function errorFrom(r: Response): Promise<ApiError> {
  let body: Schemas["Error"] | undefined;
  try {
    const j = (await r.json()) as unknown;
    if (j && typeof j === "object" && "error" in j) body = j as Schemas["Error"];
  } catch {
    /* not JSON */
  }
  return new ApiError(r.status, body);
}

export async function api<P extends keyof paths, M extends Method & keyof paths[P]>(
  method: M,
  path: P,
  opts: RequestOptions<Op<P, M>> = {},
): Promise<Success<Op<P, M>>> {
  const url = buildUrl(
    path as string,
    opts.path as Record<string, unknown> | undefined,
    opts.query as Record<string, unknown> | undefined,
  );
  const init: RequestInit = { method: method.toUpperCase() };
  if (opts.signal) init.signal = opts.signal;
  if (opts.form) init.body = opts.form;
  else if (opts.body !== undefined) {
    init.headers = { "Content-Type": "application/json" };
    init.body = JSON.stringify(opts.body);
  }
  let r: Response;
  try {
    r = await fetch(url, init);
  } catch (e) {
    if (e instanceof DOMException && e.name === "AbortError") throw e;
    throw new ApiError(0, { error: { code: "network", message: "The server cannot be reached" } });
  }
  if (!r.ok) throw await errorFrom(r);
  if (r.status === 204) return undefined as Success<Op<P, M>>;
  const text = await r.text();
  return (text ? JSON.parse(text) : undefined) as Success<Op<P, M>>;
}
