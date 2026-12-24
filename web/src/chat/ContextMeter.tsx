import { CONTEXT_TOKENS, fmtInt } from "./turn";

/** Tokens in the chat's context against its mode's size. */
export function ContextMeter({ used, mode, max: given }: { used: number | null; mode: string; max?: number | undefined }) {
  const max = given || (CONTEXT_TOKENS[mode] ?? 0);
  const frac = used !== null && max ? Math.min(1, used / max) : 0;
  const level = frac > 0.9 ? "bad" : frac > 0.7 ? "warn" : "ok";
  return (
    <div className="ctx-meter" title={used === null ? "No turn yet" : `${fmtInt(used)} of ${fmtInt(max)} tokens`}>
      <span className="muted small">Context</span>
      <div className="meter" role="meter" aria-label="Context used" aria-valuemin={0} aria-valuemax={max} aria-valuenow={used ?? 0}>
        <div className={`meter-fill ${level}`} style={{ width: `${(frac * 100).toFixed(1)}%` }} />
      </div>
      <span className="mono small">{used === null ? "—" : `${(used / 1000).toFixed(1)}k`} / {mode}</span>
    </div>
  );
}
