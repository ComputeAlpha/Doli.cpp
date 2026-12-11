import { useEffect, useRef } from "react";
import { TOPK, VISITS, visitLayer, type Frames } from "../telemetry/frames";

const EXPERTS = 128;
const CW = 5;
const CH = 6;
const LABEL = 54;
const ENT = 46;

/**
 * One token's routing: a row per layer visit (48, in the order the token ran
 * them) and a column per expert (128). The 8 routed experts of each visit
 * are lit by their gate weight; the bar on the right is the router's
 * entropy for the visit.
 */
export function RoutingGrid({ frames, index }: { frames: Frames; index: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const W = LABEL + EXPERTS * CW + 8 + ENT;
  const Hh = VISITS * CH + 14;
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = W * dpr;
    c.height = Hh * dpr;
    const g = c.getContext("2d");
    if (!g) return;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, W, Hh);
    g.font = "9px ui-monospace, monospace";
    let maxGate = 0;
    for (let k = 0; k < VISITS * TOPK; k++) maxGate = Math.max(maxGate, frames.gates[index * VISITS * TOPK + k]!);
    let maxEnt = 0;
    for (let v = 0; v < VISITS; v++) maxEnt = Math.max(maxEnt, frames.routerEntropy[index * VISITS + v]!);
    for (let v = 0; v < VISITS; v++) {
      const y = v * CH;
      const { layer, pass } = visitLayer(v);
      g.fillStyle = v % 2 ? "#070707" : "#0b0b0b";
      g.fillRect(LABEL, y, EXPERTS * CW, CH);
      if (v === 6 || v === 18 || v === 30 || v === 42) {
        g.fillStyle = "#333";
        g.fillRect(0, y, W, 1);
      }
      if (v % 2 === 0 || v === 6 || v === 42) {
        g.fillStyle = "#666";
        g.fillText(`L${layer}${pass ? ` p${pass}` : ""}`, 2, y + CH + 1);
      }
      for (let k = 0; k < TOPK; k++) {
        const e = frames.experts[(index * VISITS + v) * TOPK + k]!;
        const gate = frames.gates[(index * VISITS + v) * TOPK + k]!;
        const a = maxGate ? 0.25 + 0.75 * (gate / maxGate) : 1;
        g.fillStyle = pass ? `rgba(0,229,255,${a})` : `rgba(0,255,156,${a})`;
        g.fillRect(LABEL + e * CW, y, CW - 1, CH - 1);
      }
      const ent = frames.routerEntropy[index * VISITS + v]!;
      g.fillStyle = "#d500f9";
      g.fillRect(LABEL + EXPERTS * CW + 8, y + 1, maxEnt ? (ent / maxEnt) * ENT : 0, CH - 2);
    }
    g.fillStyle = "#666";
    for (const e of [0, 32, 64, 96, 127]) g.fillText(String(e), LABEL + e * CW, VISITS * CH + 11);
    g.fillText("entropy", LABEL + EXPERTS * CW + 8, VISITS * CH + 11);
  }, [frames, index, W, Hh]);

  const list = Array.from({ length: VISITS }, (_, v) => {
    const ids = Array.from({ length: TOPK }, (_, k) => frames.experts[(index * VISITS + v) * TOPK + k]);
    const { layer, pass } = visitLayer(v);
    return `visit ${v} layer ${layer}${pass ? ` pass ${pass}` : ""}: experts ${ids.join(", ")}`;
  });
  return (
    <figure className="routing">
      <canvas ref={ref} style={{ width: W, height: Hh }} aria-describedby="routing-desc" role="img" aria-label={`Routing of token ${index + 1}`} />
      <figcaption className="small muted">
        Rows: the 48 layer visits in order (layers 0–5, the loop 6–17 three times, 18–23). Columns: experts 0–127, lit by gate weight; green outside the loop, cyan inside.
      </figcaption>
      <details className="small">
        <summary className="muted">As text</summary>
        <ul id="routing-desc" className="mono routing-list">{list.map((x) => <li key={x}>{x}</li>)}</ul>
      </details>
    </figure>
  );
}
