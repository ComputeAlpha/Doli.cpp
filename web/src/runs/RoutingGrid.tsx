import { useEffect, useRef } from "react";
import { shapeOfVersion } from "../api/model";
import { TOPK, visitLayer, type Frames } from "../telemetry/frames";

const CH = 6;
const LABEL = 54;
const ENT = 46;

/**
 * One token's routing: a row per layer visit (Inkling 48, in the order the
 * token ran them; Qwen4 40) and a column per expert (128 or 256). The 8
 * routed experts of each visit are lit by their gate weight; the bar on the
 * right is the router's entropy for the visit. Qwen4: experts not resident
 * in VRAM are not known per expert, so the row label carries the visit's
 * cold count.
 */
export function RoutingGrid({ frames, index }: { frames: Frames; index: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const version = frames.version;
  const VISITS = frames.visits;
  const EXPERTS = shapeOfVersion(version).experts;
  const CW = EXPERTS > 128 ? 3 : 5;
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
      const { layer, pass } = visitLayer(v, version);
      const qsa = version === 2 && v % 4 === 3;
      g.fillStyle = v % 2 ? "#070707" : "#0b0b0b";
      g.fillRect(LABEL, y, EXPERTS * CW, CH);
      if (version === 1 ? v === 6 || v === 18 || v === 30 || v === 42 : v > 0 && v % 4 === 0) {
        g.fillStyle = "#333";
        g.fillRect(0, y, W, 1);
      }
      if (version === 2 ? v % 2 === 1 : v % 2 === 0 || v === 6 || v === 42) {
        g.fillStyle = qsa ? "#d500f9" : "#666";
        const cold = version === 2 ? frames.cold[index * VISITS + v]! : 0;
        g.fillText(`L${layer}${pass ? ` p${pass}` : ""}${cold ? ` c${cold}` : ""}`, 2, y + CH + 1);
      }
      for (let k = 0; k < TOPK; k++) {
        const e = frames.experts[(index * VISITS + v) * TOPK + k]!;
        const gate = frames.gates[(index * VISITS + v) * TOPK + k]!;
        const a = maxGate ? 0.25 + 0.75 * (gate / maxGate) : 1;
        g.fillStyle = pass || qsa ? `rgba(0,229,255,${a})` : `rgba(0,255,156,${a})`;
        g.fillRect(LABEL + e * CW, y, CW - 1, CH - 1);
      }
      const ent = frames.routerEntropy[index * VISITS + v]!;
      g.fillStyle = "#d500f9";
      g.fillRect(LABEL + EXPERTS * CW + 8, y + 1, maxEnt ? (ent / maxEnt) * ENT : 0, CH - 2);
    }
    g.fillStyle = "#666";
    for (const e of [0, EXPERTS / 4, EXPERTS / 2, (3 * EXPERTS) / 4, EXPERTS - 1]) g.fillText(String(e), LABEL + e * CW, VISITS * CH + 11);
    g.fillText("entropy", LABEL + EXPERTS * CW + 8, VISITS * CH + 11);
  }, [frames, index, W, Hh, VISITS, EXPERTS, CW, version]);

  const list = Array.from({ length: VISITS }, (_, v) => {
    const ids = Array.from({ length: TOPK }, (_, k) => frames.experts[(index * VISITS + v) * TOPK + k]);
    const { layer, pass } = visitLayer(v, version);
    const cold = version === 2 ? `, ${frames.cold[index * VISITS + v]} not in VRAM` : "";
    return `visit ${v} layer ${layer}${pass ? ` pass ${pass}` : ""}: experts ${ids.join(", ")}${cold}`;
  });
  return (
    <figure className="routing">
      <canvas ref={ref} style={{ width: W, height: Hh }} aria-describedby="routing-desc" role="img" aria-label={`Routing of token ${index + 1}`} />
      <figcaption className="small muted">
        {version === 2
          ? <>Rows: the {VISITS} layers in order; QSA layers (3, 7, …, 39) in cyan, c<i>n</i>: experts not resident in VRAM. Columns: experts 0–{EXPERTS - 1}, lit by gate weight.</>
          : <>Rows: the 48 layer visits in order (layers 0–5, the loop 6–17 three times, 18–23). Columns: experts 0–127, lit by gate weight; green outside the loop, cyan inside.</>}
      </figcaption>
      <details className="small">
        <summary className="muted">As text</summary>
        <ul id="routing-desc" className="mono routing-list">{list.map((x) => <li key={x}>{x}</li>)}</ul>
      </details>
    </figure>
  );
}
