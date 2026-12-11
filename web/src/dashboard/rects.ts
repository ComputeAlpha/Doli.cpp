// Coloured rectangles in one draw call (bars, bands, markers).
import type { Regl } from "regl";

export class RectBatch {
  pos: Float32Array;
  col: Float32Array;
  n = 0;
  constructor(cap = 4096) {
    this.pos = new Float32Array(cap * 12);
    this.col = new Float32Array(cap * 24);
  }
  reset() { this.n = 0; }
  /** Rectangle in buffer pixels (y down) of a `w` × `h` buffer; colour as [r, g, b, a] 0–1. */
  add(x0: number, y0: number, x1: number, y1: number, w: number, h: number, c: readonly number[]) {
    if (this.n * 12 + 12 > this.pos.length) {
      const p = new Float32Array(this.pos.length * 2); p.set(this.pos); this.pos = p;
      const q = new Float32Array(this.col.length * 2); q.set(this.col); this.col = q;
    }
    const X0 = (x0 / w) * 2 - 1, X1 = (x1 / w) * 2 - 1, Y0 = 1 - (y0 / h) * 2, Y1 = 1 - (y1 / h) * 2;
    this.pos.set([X0, Y0, X1, Y0, X0, Y1, X0, Y1, X1, Y0, X1, Y1], this.n * 12);
    for (let k = 0; k < 6; k++) this.col.set(c, this.n * 24 + k * 4);
    this.n++;
  }
}

export function rectCommand(regl: Regl) {
  const pos = regl.buffer({ usage: "dynamic", type: "float", length: 4 });
  const col = regl.buffer({ usage: "dynamic", type: "float", length: 4 });
  const cmd = regl({
    vert: "precision mediump float; attribute vec2 p; attribute vec4 c; varying vec4 vc; void main(){ vc = c; gl_Position = vec4(p, 0.0, 1.0); }",
    frag: "precision mediump float; varying vec4 vc; void main(){ gl_FragColor = vec4(vc.rgb * vc.a, vc.a); }",
    attributes: { p: pos, c: col },
    count: regl.prop<{ count: number }, "count">("count"),
    blend: { enable: true, func: { src: "one", dst: "one minus src alpha" } },
    depth: { enable: false },
  });
  return (b: RectBatch) => {
    if (!b.n) return;
    pos({ data: b.pos.subarray(0, b.n * 12) });
    col({ data: b.col.subarray(0, b.n * 24) });
    cmd({ count: b.n * 6 });
  };
}

export function hex(c: string, a = 1): [number, number, number, number] {
  const n = parseInt(c.slice(1), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255, a];
}
