// Live turns, one per chat at most (sse.md: one turn per chat). The store
// outlives routes: leaving a chat does not close its stream, because closing
// the stream cancels the turn on the server (frontend.md §5 rule 4).

import { create } from "zustand";
import { api, ApiError, type Schemas } from "../api/client";
import { queryClient } from "../api/queries";
import { sendMessage } from "../api/sse";
import { toast } from "../components/toasts";
import { applyEvent, emptyTurn, type TurnView } from "./turn";

interface Live {
  turn: TurnView;
  jobId: number | null;
  controller: AbortController;
}

interface StreamsState {
  live: Record<number, Live>;
  /** Stats of turns that ended in this session, by user message id (stored messages do not carry them). */
  stats: Record<number, Schemas["EvStats"]>;
}

export const useStreams = create<StreamsState>(() => ({ live: {}, stats: {} }));

let seq = 0;

function update(chatId: number, f: (l: Live) => Live) {
  useStreams.setState((s) => {
    const l = s.live[chatId];
    return l ? { live: { ...s.live, [chatId]: f(l) } } : s;
  });
}

function remove(chatId: number) {
  useStreams.setState((s) => {
    const { [chatId]: _, ...rest } = s.live;
    return { live: rest };
  });
}

export const chatKeys = {
  messages: (chatId: number) => ["chat", chatId, "messages"] as const,
  chat: (chatId: number) => ["chat", chatId] as const,
  lastRun: (chatId: number) => ["chat", chatId, "last-run"] as const,
};

export interface SendInput {
  content: string;
  files: File[];
  options: Omit<Schemas["NewMessage"], "content" | "images">;
}

/** Sends a message and follows the turn to its end. Resolves when the turn ends. */
export async function startTurn(chatId: number, input: SendInput): Promise<void> {
  if (useStreams.getState().live[chatId]) return;
  const controller = new AbortController();
  const localImages = input.files.map((f) => URL.createObjectURL(f));
  const turn = emptyTurn(`live${++seq}`, input.content, localImages);
  useStreams.setState((s) => ({ live: { ...s.live, [chatId]: { turn, jobId: null, controller } } }));

  let body: Schemas["NewMessage"] | FormData;
  if (input.files.length) {
    const form = new FormData();
    form.set("content", input.content);
    form.set("options", JSON.stringify(input.options));
    for (const f of input.files) form.append("files", f, f.name);
    body = form;
  } else {
    body = { content: input.content, ...input.options };
  }

  try {
    const stream = await sendMessage(chatId, body, controller.signal);
    update(chatId, (l) => ({ ...l, jobId: stream.jobId }));
    for await (const e of stream.events) {
      update(chatId, (l) => ({ ...l, turn: applyEvent(l.turn, e), jobId: e.event === "queue" ? e.data.job_id : l.jobId }));
    }
    const current = useStreams.getState().live[chatId]?.turn;
    if (current?.status === "streaming") {
      // The stream closed without done/error (sse.md: no resume): read the stored state.
      update(chatId, (l) => ({ ...l, turn: { ...l.turn, status: "error", error: { code: "disconnected", message: "The stream ended early" } } }));
    }
  } catch (err) {
    if (controller.signal.aborted) {
      update(chatId, (l) => ({ ...l, turn: { ...l.turn, status: "cancelled", stopReason: "cancelled", phase: undefined } }));
    } else {
      const e = err instanceof ApiError ? err : new ApiError(0, { error: { code: "network", message: String(err) } });
      if (e.code === "chat_busy") toast("A turn is already running in this chat.", "warn");
      update(chatId, (l) => ({ ...l, turn: { ...l.turn, status: "error", error: { code: e.code, message: e.message }, phase: undefined } }));
    }
  }

  const ended = useStreams.getState().live[chatId]?.turn;
  if (ended?.stats && ended.user.id !== null) {
    const { id } = ended.user;
    const stats = ended.stats;
    useStreams.setState((s) => ({ stats: { ...s.stats, [id]: stats } }));
  }

  // Swap the live turn for the stored one once the history has it.
  await Promise.all([
    queryClient.invalidateQueries({ queryKey: chatKeys.chat(chatId), exact: true }),
    queryClient.invalidateQueries({ queryKey: chatKeys.messages(chatId) }),
    queryClient.invalidateQueries({ queryKey: ["chats"] }),
    queryClient.invalidateQueries({ queryKey: chatKeys.lastRun(chatId) }),
  ]);
  const final = useStreams.getState().live[chatId]?.turn;
  // A turn rejected before it started (no user message stored) stays visible with its error until dismissed.
  if (final && final.status === "error" && final.user.id === null) return;
  for (const u of localImages) URL.revokeObjectURL(u);
  remove(chatId);
}

/** Dismisses a failed turn that was never stored. */
export function dismissTurn(chatId: number) {
  const l = useStreams.getState().live[chatId];
  if (l && l.turn.status !== "streaming") {
    for (const u of l.turn.user.localImages ?? []) URL.revokeObjectURL(u);
    remove(chatId);
  }
}

/**
 * Cancels through the API, so the stream ends with done (stop_reason
 * cancelled) and the partial answer is stored. Aborts the connection if the
 * server does not end the stream within 3 s.
 */
export async function cancelTurn(chatId: number) {
  const l = useStreams.getState().live[chatId];
  if (!l) return;
  try {
    await api("post", "/api/generation/cancel", { body: l.jobId !== null ? { job_id: l.jobId } : { chat_id: chatId } });
  } catch {
    /* fall through to abort */
  }
  setTimeout(() => {
    if (useStreams.getState().live[chatId]?.turn.status === "streaming") l.controller.abort();
  }, 3000);
}
