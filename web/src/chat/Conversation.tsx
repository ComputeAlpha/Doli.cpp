import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, ApiError, type Schemas } from "../api/client";
import { effortChoices, hasCap, imageMaxTokens, modeCtx, modeNames, nextMode as nextModeOf, useModel } from "../api/model";
import { keys } from "../api/queries";
import { toast } from "../components/toasts";
import { useLive, useLiveStore } from "../stores/live";
import { chatTitle } from "./ChatList";
import { CitationPanel } from "./CitationPanel";
import { Composer } from "./Composer";
import { ContextMeter } from "./ContextMeter";
import { Citations, type CitationCtx } from "./Markdown";
import { cancelTurn, chatKeys, dismissTurn, startTurn, useStreams, type SendInput } from "./streams";
import { SummaryBlock, TurnBlock } from "./TurnBlock";
import { fromMessages, type TurnView } from "./turn";

type Chat = Schemas["Chat"];
type Passage = Schemas["Passage"];


function useNow(active: boolean, ms = 500) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active) return;
    const t = setInterval(() => setNow(Date.now()), ms);
    return () => clearInterval(t);
  }, [active, ms]);
  return now;
}

export function Conversation({ chatId, projects }: { chatId: number; projects: Schemas["Project"][] }) {
  const qc = useQueryClient();
  const navigate = useNavigate();
  useLive();

  const chat = useQuery({
    queryKey: chatKeys.chat(chatId),
    queryFn: ({ signal }) => api("get", "/api/chats/{id}", { path: { id: chatId }, signal }),
  });
  const messages = useQuery({
    queryKey: chatKeys.messages(chatId),
    queryFn: ({ signal }) => api("get", "/api/chats/{id}/messages", { path: { id: chatId }, signal }),
  });
  const lastRun = useQuery({
    queryKey: chatKeys.lastRun(chatId),
    queryFn: ({ signal }) => api("get", "/api/runs", { query: { chat_id: chatId, kind: "chat", limit: 1 }, signal }),
  });
  const model = useModel();
  const settings = useQuery({ queryKey: ["settings"], queryFn: ({ signal }) => api("get", "/api/settings", { signal }), staleTime: 60_000 });
  // The engine's mode: an agent request may have switched it above this chat's (V0).
  const engineMode = useQuery({
    queryKey: keys.system, queryFn: ({ signal }) => api("get", "/api/system", { signal }),
    refetchInterval: 30_000, staleTime: 10_000, select: (x) => x.context_mode,
  }).data;
  const live = useStreams((s) => s.live[chatId]);
  const liveTps = useLiveStore((s) => (s.conn === "open" ? (s.stats?.tps ?? 0) : 0));

  const patch = useMutation({
    mutationFn: (body: Schemas["ChatFields"]) => api("patch", "/api/chats/{id}", { path: { id: chatId }, body }),
    onSuccess: (c) => {
      qc.setQueryData(chatKeys.chat(chatId), c);
      void qc.invalidateQueries({ queryKey: ["chats"] });
    },
    onError: (e) => toast(e.message, "error"),
  });
  const del = useMutation({
    mutationFn: () => api("delete", "/api/chats/{id}", { path: { id: chatId } }),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["chats"] });
      navigate("/chat");
    },
    onError: (e) => toast(e instanceof ApiError && e.status === 409 ? "Stop the running turn before deleting this chat." : e.message, "error"),
  });

  const sessionStats = useStreams((s) => s.stats);
  const history = useMemo(() => {
    const items = fromMessages(messages.data?.messages ?? []);
    for (const h of items)
      if (h.kind === "turn" && h.turn.user.id !== null && sessionStats[h.turn.user.id]) h.turn.stats = sessionStats[h.turn.user.id];
    return items;
  }, [messages.data, sessionStats]);
  const imagesInChat = useMemo(
    () => (messages.data?.messages ?? []).reduce((n, m) => n + m.images.length, 0),
    [messages.data],
  );

  // Every passage seen in the chat, so a chip resolves even when it cites an earlier turn's passage.
  const [panel, setPanel] = useState<Passage | null>(null);
  const citeCtx: CitationCtx = useMemo(() => {
    const passages: Record<string, Passage> = {};
    for (const h of history) if (h.kind === "turn") Object.assign(passages, h.turn.passages);
    if (live) Object.assign(passages, live.turn.passages);
    return { passages, open: setPanel };
  }, [history, live]);

  // Context used: the live turn's figures, else the chat's last run.
  const streaming = live?.turn.status === "streaming";
  const now = useNow(streaming);
  const used = contextUsed(live?.turn, lastRun.data?.runs[0]);
  const tps = streaming ? (liveTps > 0 ? liveTps : clientRate(live.turn, now)) : null;

  // Keep the view at the bottom while new text arrives, unless the reader scrolled up.
  const scroller = useRef<HTMLDivElement>(null);
  const pinned = useRef(true);
  useLayoutEffect(() => {
    const el = scroller.current;
    if (el && pinned.current) el.scrollTop = el.scrollHeight;
  });
  useEffect(() => {
    pinned.current = true;
    setPanel(null);
  }, [chatId]);

  const send = useCallback(
    (input: SendInput) => {
      pinned.current = true;
      void startTurn(chatId, input);
    },
    [chatId],
  );

  if (chat.isError) {
    return (
      <div className="conversation empty-state">
        <p className="danger">{chat.error instanceof ApiError && chat.error.status === 404 ? "This chat no longer exists." : chat.error.message}</p>
      </div>
    );
  }
  const c: Chat | undefined = chat.data;
  const project = c?.project_id !== null && c?.project_id !== undefined ? projects.find((p) => p.id === c.project_id) : undefined;
  const modes = modeNames(model);
  const efforts = effortChoices(model);
  const nextMode = c ? nextModeOf(model, c.context_mode) : undefined;
  const webKey = settings.data?.web_search.api_key_set ?? true;

  return (
    <Citations.Provider value={citeCtx}>
      <div className={`conversation${panel ? " with-panel" : ""}`}>
        <div className="conv-main">
          <header className="conv-head">
            <div className="conv-title">
              {c ? <TitleEditor chat={c} onSave={(title) => patch.mutate({ title })} /> : <div className="skeleton" style={{ width: 180, height: 18 }} />}
              {project ? <span className="tag">{project.name}</span> : c ? <span className="tag muted">ad hoc</span> : null}
            </div>
            {c ? (
              <div className="conv-controls">
                <label className="ctl">
                  <span className="muted small">Mode</span>
                  <select className="input" value={c.context_mode} disabled={streaming} onChange={(e) => patch.mutate({ context_mode: e.target.value as Chat["context_mode"] })} aria-label="Context mode">
                    {modes.map((m) => <option key={m} value={m}>{m}</option>)}
                    {!modes.includes(c.context_mode) ? <option value={c.context_mode}>{c.context_mode} (another model's)</option> : null}
                  </select>
                  {engineMode && modeCtx(model, engineMode) > modeCtx(model, c.context_mode) ? (
                    <span className="muted small mono" title={`The engine is in ${engineMode} (switched up for a larger chat or an agent request); this chat runs in it until something switches it back.`}>
                      engine {engineMode}
                    </span>
                  ) : null}
                </label>
                <label className="ctl">
                  <span className="muted small">Effort</span>
                  <select
                    className="input"
                    value={typeof c.reasoning_effort === "string" ? c.reasoning_effort : "default"}
                    onChange={(e) => patch.mutate({ reasoning_effort: e.target.value === "default" ? null : (e.target.value as Schemas["Effort"]) })}
                    aria-label="Reasoning effort"
                  >
                    <option value="default">default</option>
                    {efforts.map((x) => <option key={x} value={x}>{x}</option>)}
                    {c.reasoning_effort !== null && !efforts.includes(String(c.reasoning_effort)) ? (
                      <option value={String(c.reasoning_effort)}>{String(c.reasoning_effort)}</option>
                    ) : null}
                  </select>
                </label>
                <label className="toggle" title={webKey ? "Let the model search the web" : "No web search key is set (Settings)"}>
                  <input type="checkbox" checked={c.web_search_enabled} disabled={!webKey && !c.web_search_enabled} onChange={(e) => patch.mutate({ web_search_enabled: e.target.checked })} />
                  Web search
                </label>
                <ContextMeter used={used} mode={c.context_mode} max={modeCtx(model, c.context_mode)} />
                <span className="tps mono" title="Decode speed">{tps !== null ? `${tps.toFixed(1)} tok/s` : ""}</span>
                <button className="btn ghost danger-hover" onClick={() => confirm(`Delete "${chatTitle(c)}" with its messages and runs?`) && del.mutate()} aria-label="Delete chat">Delete</button>
              </div>
            ) : null}
          </header>

          <div className="history" ref={scroller} onScroll={(e) => {
            const el = e.currentTarget;
            pinned.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
          }}>
            <div className="history-inner">
              {messages.isPending ? (
                <div className="turn"><div className="skeleton" style={{ height: 40, width: "60%", marginLeft: "auto" }} /><div className="skeleton" style={{ height: 80, marginTop: 16 }} /></div>
              ) : null}
              {history.map((h) =>
                h.kind === "summary" ? (
                  <SummaryBlock key={h.summary.key} content={h.summary.content} through={h.summary.through} />
                ) : (
                  <TurnBlock key={h.turn.key} turn={h.turn} servedModel={model} />
                ),
              )}
              {live && !history.some((h) => h.kind === "turn" && h.turn.user.id !== null && h.turn.user.id === live.turn.user.id) ? (
                <TurnBlock
                  turn={live.turn}
                  onDismiss={() => dismissTurn(chatId)}
                  onSwitchMode={nextMode ? () => { patch.mutate({ context_mode: nextMode }); dismissTurn(chatId); } : undefined}
                />
              ) : null}
              {messages.data && !history.length && !live ? (
                <div className="empty-state muted">
                  {project ? `Ask about the documents in ${project.name}. Answers cite their sources.` : "Start the conversation."}
                </div>
              ) : null}
            </div>
          </div>

          <div className="composer-wrap">
            <Composer
              busy={streaming}
              disabled={c ? undefined : "Loading…"}
              imagesInChat={imagesInChat}
              vision={hasCap(model, "vision")}
              imageTokens={settings.data?.vision.max_image_tokens ?? imageMaxTokens(model)}
              thinkHarder={hasCap(model, "reasoning") ? String(settings.data?.reasoning_effort.think_harder ?? "") : null}
              onSend={send}
              onCancel={() => void cancelTurn(chatId)}
            />
          </div>
        </div>
        {panel ? <CitationPanel passage={panel} onClose={() => setPanel(null)} /> : null}
      </div>
    </Citations.Provider>
  );
}

function TitleEditor({ chat, onSave }: { chat: Chat; onSave: (t: string) => void }) {
  const [editing, setEditing] = useState(false);
  const [value, setValue] = useState(chat.title);
  useEffect(() => setValue(chat.title), [chat.title]);
  if (!editing)
    return (
      <h1 className="conv-name" title="Click to rename" onClick={() => setEditing(true)}>
        {chatTitle(chat)}
      </h1>
    );
  const done = (save: boolean) => {
    setEditing(false);
    if (save && value.trim() !== chat.title) onSave(value.trim());
    else setValue(chat.title);
  };
  return (
    <input
      className="input conv-name-input"
      autoFocus
      value={value}
      maxLength={500}
      aria-label="Chat title"
      onChange={(e) => setValue(e.target.value)}
      onBlur={() => done(true)}
      onKeyDown={(e) => {
        if (e.key === "Enter") done(true);
        if (e.key === "Escape") done(false);
      }}
    />
  );
}

/** Tokens in context: the live turn's prompt plus what it has generated, else the last run's. */
export function contextUsed(turn: TurnView | undefined, run: Schemas["RunSummary"] | undefined): number | null {
  if (turn?.stats) return turn.stats.prompt_tokens + turn.stats.output_tokens;
  if (turn && turn.status === "streaming") {
    const prompt = turn.phase?.prompt_tokens;
    if (typeof prompt === "number") return prompt + turn.pieces;
  }
  if (run && run.prompt_tokens !== null) return run.prompt_tokens + (run.output_tokens ?? 0);
  return null;
}

/** Pieces decoded per second since the first token (a client-side estimate). */
function clientRate(turn: TurnView, now: number): number {
  if (turn.generatingSince === undefined || turn.pieces < 2) return 0;
  const s = (now - turn.generatingSince) / 1000;
  return s > 0.2 ? turn.pieces / s : 0;
}
