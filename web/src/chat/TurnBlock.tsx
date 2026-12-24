import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { modelLabel, type ModelInfo } from "../api/model";
import { Markdown } from "./Markdown";
import { ToolCardView } from "./ToolCard";
import { describePhase, finalAnswer, fmtInt, fmtMs, isProcessing, type Round, type TurnView } from "./turn";

const STOP_NOTES: Record<string, string> = {
  length: "The answer reached the token limit.",
  context: "The context filled up before the answer finished.",
  cancelled: "Cancelled.",
  tool_limit: "Stopped after the maximum number of tool rounds; this is the last round's text.",
};

function Reasoning({ text, live }: { text: string; live: boolean }) {
  const [open, setOpen] = useState(live);
  useEffect(() => setOpen(live), [live]);
  if (!text.trim()) return null;
  return (
    <details className="reasoning" open={open} onToggle={(e) => setOpen((e.target as HTMLDetailsElement).open)}>
      <summary>
        <span>Reasoning</span>
        <span className="muted mono small">{live ? "thinking…" : `${fmtInt(text.length)} chars`}</span>
      </summary>
      <div className="reasoning-text">{text}</div>
    </details>
  );
}

function RoundView({ r, turn, isLast }: { r: Round; turn: TurnView; isLast: boolean }) {
  const streaming = turn.status === "streaming";
  const answering = streaming && isLast && r.answer.length > 0;
  return (
    <div className="round" data-round={r.round}>
      {r.round > 0 ? <Reasoning text={r.reasoning} live={streaming && isLast && !answering && r.tools.length === 0} /> : null}
      {r.tools.map((c) => (
        <ToolCardView key={c.id} card={c} retrieval={c.auto ? turn.retrieval : undefined} />
      ))}
    </div>
  );
}

export function TurnBlock({ turn, onDismiss, onSwitchMode, servedModel }: { turn: TurnView; onDismiss?: (() => void) | undefined; onSwitchMode?: (() => void) | undefined; servedModel?: ModelInfo | undefined }) {
  // A badge when another model than the served one wrote the answer.
  const otherModel = turn.modelId && servedModel && turn.modelId !== servedModel.id ? modelLabel(servedModel, turn.modelId) : null;
  const answer = finalAnswer(turn);
  const streaming = turn.status === "streaming";
  const phase = describePhase(turn);
  // The answer is the last round with text; earlier rounds' text (rare) stays with its round.
  const answerRound = [...turn.rounds].reverse().find((r) => r.answer.trim())?.round;
  const stats = turn.stats;

  return (
    <article className="turn" aria-label="Turn">
      <div className="user-msg">
        {turn.user.localImages?.length || turn.user.images.length ? (
          <div className="user-images">
            {turn.user.images.map((im) => <img key={im.id} src={im.url} alt="" width={im.width} height={im.height} />)}
            {(turn.user.localImages ?? []).map((u) => <img key={u} src={u} alt="" />)}
          </div>
        ) : null}
        <div className="user-text">{turn.user.content}</div>
      </div>

      <div className="assistant">
        {turn.rounds.map((r, i) => (
          <RoundView key={r.round} r={r} turn={turn} isLast={i === turn.rounds.length - 1} />
        ))}
        {answer ? (
          <div className={`answer${streaming ? " streaming" : ""}`} data-round={answerRound}>
            <Markdown text={answer} streaming={streaming} />
          </div>
        ) : null}

        {phase ? (
          <div className="phase" role="status">
            {isProcessing(turn) ? <div className="spectrum-bar phase-bar" aria-hidden /> : null}
            <span className="muted">{phase}</span>
          </div>
        ) : null}

        {turn.status === "error" ? (
          <div className="turn-error panel" role="alert">
            <div><span className="danger mono">{turn.error?.code}</span> {turn.error?.message}</div>
            {turn.error?.code === "context_overflow" ? (
              <div className="row">
                {onSwitchMode ? <button className="btn primary" onClick={onSwitchMode}>Switch to a larger context mode</button> : null}
                <Link className="btn" to="/chat?new=1">Start a new chat</Link>
              </div>
            ) : turn.error?.code.startsWith("engine_") ? (
              <div className="muted small">The engine restarts on its own; watch its state in the sidebar and send again when it is ready.</div>
            ) : null}
            {onDismiss && turn.user.id === null ? <button className="btn" onClick={onDismiss}>Dismiss</button> : null}
          </div>
        ) : null}

        {turn.stopReason && turn.stopReason !== "stop" ? <div className="stop-note muted">{STOP_NOTES[turn.stopReason] ?? turn.stopReason}</div> : null}

        {!streaming && (stats || turn.runIds.length || otherModel) ? (
          <div className="turn-foot mono muted">
            {otherModel ? <span className="tag model-tag" title={`Written by ${otherModel}; this server now serves ${servedModel!.label}`}>{otherModel}</span> : null}
            {stats ? (
              <>
                <span title="time to first token">ttft {fmtMs(stats.timings.ttft_ms as number | undefined)}</span>
                <span>{typeof stats.timings.decode_tps === "number" ? `${stats.timings.decode_tps.toFixed(1)} tok/s` : ""}</span>
                <span>{fmtInt(stats.turn?.output_tokens ?? stats.output_tokens)} tokens</span>
                {stats.turn ? <span>{stats.turn.rounds} rounds · {stats.turn.tool_calls} tools</span> : null}
                <span>{fmtMs((stats.turn?.total_ms ?? stats.timings.total_ms) as number | undefined)}</span>
              </>
            ) : null}
            {turn.runIds.length ? (
              <span>
                {turn.runIds.length === 1 ? "run " : "runs "}
                {turn.runIds.map((id, i) => (
                  <Link key={id} to={`/runs/${id}`}>{i ? ", " : ""}#{id}</Link>
                ))}
              </span>
            ) : null}
          </div>
        ) : null}
      </div>
    </article>
  );
}

export function SummaryBlock({ content, through }: { content: string; through: number | null }) {
  return (
    <details className="summary-block panel">
      <summary className="muted">Earlier messages summarised{through !== null ? ` (through message ${through})` : ""}</summary>
      <Markdown text={content} citations={false} />
    </details>
  );
}
