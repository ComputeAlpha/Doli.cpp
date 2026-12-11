// Compile-time checks: typical calls of each screen of spec section 9 type-check
// against the contract. Not run; `tsc --noEmit` is the test.

import { DoliClient, sendMessage, type Schemas } from "./client";

export async function usage(api: DoliClient): Promise<void> {
  // Chats.
  const page = await api.call("get", "/api/chats", { query: { limit: 20, project_id: 3 } });
  const first: Schemas["Chat"] | undefined = page.chats[0];
  const chat = await api.call("post", "/api/chats", { body: { title: "Ideas", context_mode: "64k", reasoning_effort: "high" } });
  const n: number = chat.message_count;
  await api.call("patch", "/api/chats/{id}", { path: { id: chat.id }, body: { web_search_enabled: true } });
  const msgs = await api.call("get", "/api/chats/{id}/messages", { path: { id: chat.id }, query: { after_id: 10 } });
  for (const m of msgs.messages) {
    const role: "system" | "user" | "assistant" | "tool" = m.role;
    const cites = m.citations?.map((p) => `${p.path}:${p.line_start}`);
    void role;
    void cites;
  }
  for await (const e of sendMessage("", chat.id, { content: "hello", think_harder: true })) {
    switch (e.event) {
      case "token":
        e.data.text.toUpperCase();
        break;
      case "tool_call":
        e.data.round.toFixed();
        break;
      case "status":
        if (e.data.state === "generating") e.data.ttft_ms?.toFixed();
        break;
      case "done":
        e.data.citations?.length;
        break;
      case "error":
        e.data.code.length;
        break;
    }
  }
  await api.call("post", "/api/generation/cancel", { body: { chat_id: chat.id } });
  const q = await api.call("get", "/api/queue");
  q.active?.job_id;

  // Projects and the library.
  const p = await api.call("post", "/api/projects", { body: { name: "Workshop" } });
  await api.call("post", "/api/projects/{id}/documents", {
    path: { id: p.id },
    body: { documents: [{ path: "a.md", content: "# A" }] },
  });
  const docs = await api.call("get", "/api/projects/{id}/documents", { path: { id: p.id } });
  docs.counts.ready.toFixed();
  const d = await api.call("get", "/api/documents/{id}", { path: { id: 1 }, query: { content: "true" } });
  d.outline[0]?.title;
  const s = await api.call("post", "/api/projects/{id}/search", { path: { id: p.id }, body: { query: "hours", k: 4 } });
  s.passages[0]?.score;
  s.context.length;
  const t = await api.call("get", "/api/projects/{id}/tables/{name}", { path: { id: p.id, name: "parts" } });
  t.preview[0]?.[0];

  // System, settings, runs.
  const sys = await api.call("get", "/api/system");
  sys.devices[0]?.memory_used_mib;
  sys.engines.llm?.state;
  const st = await api.call("put", "/api/settings", { body: { kv_precision: "q8_0", sampler: { temperature: 0.7 } } });
  st.applied.length;
  const runs = await api.call("get", "/api/runs", { query: { kind: "chat" } });
  const run = await api.call("get", "/api/runs/{id}", { path: { id: runs.runs[0]?.id ?? 1 } });
  run.aggregates?.computed_at;
  const thr = await api.call("get", "/api/analytics/throughput", { query: { chat_id: 1 } });
  thr.filter.limit;
  await api.call("post", "/api/system/context-mode", { body: { mode: "128k" } });

  // Evaluation.
  const ev = await api.call("post", "/api/evals/runs", { body: { configs: [{ kv_precision: "f16", context_mode: "64k" }] } });
  const er = await api.call("get", "/api/evals/runs/{id}", { path: { id: ev.id } });
  er.results[0]?.passed;
  await api.call("delete", "/api/chats/{id}", { path: { id: chat.id } });
  void first;
  void n;
}

// These must not compile; the directives fail the check if they ever do.
export async function misuse(api: DoliClient): Promise<void> {
  // @ts-expect-error an unknown path
  await api.call("get", "/api/nope");
  // @ts-expect-error an unknown field in a body
  await api.call("post", "/api/chats", { body: { colour: "red" } });
  // @ts-expect-error a wrong enum value
  await api.call("post", "/api/system/context-mode", { body: { mode: "16k" } });
  const c = await api.call("get", "/api/chats/{id}", { path: { id: 1 } });
  // @ts-expect-error a field the contract does not have
  c.colour;
}
