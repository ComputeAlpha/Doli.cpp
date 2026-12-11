// Force-directed layout for the expert graph (Fruchterman–Reingold, fixed
// iterations, deterministic start), in the unit square. 128 nodes and a few
// hundred edges take a few milliseconds.

export function forceLayout(n: number, edges: [number, number, number][], iterations = 300): Float32Array {
  const p = new Float32Array(n * 2);
  for (let i = 0; i < n; i++) {
    const a = (i / n) * Math.PI * 2;
    p[i * 2] = 0.5 + 0.4 * Math.cos(a);
    p[i * 2 + 1] = 0.5 + 0.4 * Math.sin(a);
  }
  const maxW = Math.max(1, ...edges.map((e) => e[2]));
  const k = Math.sqrt(1 / n) * 0.9;
  const d = new Float32Array(n * 2);
  let t = 0.1;
  for (let it = 0; it < iterations; it++) {
    d.fill(0);
    for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
      const dx = p[i * 2]! - p[j * 2]!, dy = p[i * 2 + 1]! - p[j * 2 + 1]!;
      const dist2 = Math.max(1e-6, dx * dx + dy * dy);
      const f = (k * k) / dist2;
      d[i * 2]! += dx * f; d[i * 2 + 1]! += dy * f;
      d[j * 2]! -= dx * f; d[j * 2 + 1]! -= dy * f;
    }
    for (const [a, b, w] of edges) {
      const dx = p[a * 2]! - p[b * 2]!, dy = p[a * 2 + 1]! - p[b * 2 + 1]!;
      const dist = Math.max(1e-3, Math.hypot(dx, dy));
      const f = ((dist * dist) / k) * (0.3 + 0.7 * (w / maxW));
      d[a * 2]! -= (dx / dist) * f; d[a * 2 + 1]! -= (dy / dist) * f;
      d[b * 2]! += (dx / dist) * f; d[b * 2 + 1]! += (dy / dist) * f;
    }
    for (let i = 0; i < n; i++) {
      // Weak pull to the centre keeps unconnected experts on screen.
      d[i * 2]! += (0.5 - p[i * 2]!) * 0.05;
      d[i * 2 + 1]! += (0.5 - p[i * 2 + 1]!) * 0.05;
      const len = Math.max(1e-9, Math.hypot(d[i * 2]!, d[i * 2 + 1]!));
      const step = Math.min(len, t);
      p[i * 2] = Math.min(0.98, Math.max(0.02, p[i * 2]! + (d[i * 2]! / len) * step));
      p[i * 2 + 1] = Math.min(0.98, Math.max(0.02, p[i * 2 + 1]! + (d[i * 2 + 1]! / len) * step));
    }
    t *= 0.985;
  }
  return p;
}

/**
 * The expert graph's positions: experts with links are laid out by force in
 * an inner disc; experts with none sit on an outer ring, busiest first.
 */
export function graphLayout(n: number, edges: [number, number, number][], counts: ArrayLike<number>): Float32Array {
  const linked = [...new Set(edges.flatMap(([a, b]) => [a, b]))].sort((a, b) => a - b);
  const index = new Map(linked.map((e, i) => [e, i]));
  const inner = forceLayout(linked.length, edges.map(([a, b, w]) => [index.get(a)!, index.get(b)!, w]));
  // Fit the linked experts into a disc of radius 0.36 around the centre.
  let cx = 0, cy = 0;
  for (let i = 0; i < linked.length; i++) { cx += inner[i * 2]!; cy += inner[i * 2 + 1]!; }
  cx /= Math.max(1, linked.length); cy /= Math.max(1, linked.length);
  let r = 1e-9;
  for (let i = 0; i < linked.length; i++) r = Math.max(r, Math.hypot(inner[i * 2]! - cx, inner[i * 2 + 1]! - cy));
  const out = new Float32Array(n * 2);
  linked.forEach((e, i) => {
    out[e * 2] = 0.5 + ((inner[i * 2]! - cx) / r) * 0.36;
    out[e * 2 + 1] = 0.5 + ((inner[i * 2 + 1]! - cy) / r) * 0.36;
  });
  const rest = Array.from({ length: n }, (_, e) => e).filter((e) => !index.has(e)).sort((a, b) => (counts[b] ?? 0) - (counts[a] ?? 0) || a - b);
  rest.forEach((e, k) => {
    const a = (k / Math.max(1, rest.length)) * Math.PI * 2 - Math.PI / 2;
    out[e * 2] = 0.5 + 0.47 * Math.cos(a);
    out[e * 2 + 1] = 0.5 + 0.47 * Math.sin(a);
  });
  return out;
}
