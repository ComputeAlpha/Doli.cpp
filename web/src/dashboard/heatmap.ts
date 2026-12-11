// A regl heat map: a cols × rows byte texture drawn as one quad per column
// (so groups of columns can have gaps), coloured through a ramp.

import type { Regl, Texture2D } from "regl";
import { columnLayout } from "./layout";

export type Ramp = [number, number, number][];
/** Black → cyan → white: live activity. */
export const RAMP_CYAN: Ramp = [[0.035, 0.035, 0.035], [0, 0.898, 1], [1, 1, 1]];
/** Black → green → white: history counts. */
export const RAMP_GREEN: Ramp = [[0.035, 0.035, 0.035], [0, 1, 0.612], [1, 1, 1]];
/** Black → violet → white: loop change. */
export const RAMP_VIOLET: Ramp = [[0.035, 0.035, 0.035], [0.835, 0, 0.976], [1, 1, 1]];

export interface Heatmap {
  texture: Texture2D;
  /** Draw into the rectangle (buffer pixels, y down) of a `w` × `h` buffer. */
  draw: (o: { w: number; h: number; x: number; y: number; width: number; height: number; groups: number[]; gap: number; ramp: Ramp; lines: boolean }) => void;
  upload: (bytes: Uint8Array) => void;
}

export function createHeatmap(regl: Regl, cols: number, rows: number): Heatmap {
  const texture = regl.texture({ width: cols, height: rows, format: "luminance", type: "uint8", mag: "nearest", min: "nearest", data: new Uint8Array(cols * rows) });
  // Per vertex: clip position, column index, v (0 top → 1 bottom).
  const buf = regl.buffer({ usage: "dynamic", type: "float", length: cols * 6 * 4 * 4 });
  let verts = new Float32Array(cols * 6 * 4);
  const cmd = regl({
    vert: `
      precision mediump float;
      attribute vec2 position; attribute float col; attribute float v;
      varying float vcol; varying float vv;
      void main() { vcol = col; vv = v; gl_Position = vec4(position, 0.0, 1.0); }`,
    frag: `
      precision mediump float;
      uniform sampler2D cells; uniform vec2 dims; uniform vec3 c0, c1, c2; uniform float cellH, lines;
      varying float vcol; varying float vv;
      void main() {
        float row = floor(vv * dims.y);
        float a = texture2D(cells, vec2((floor(vcol) + 0.5) / dims.x, (min(row, dims.y - 1.0) + 0.5) / dims.y)).r;
        vec3 c = a < 0.6 ? mix(c0, c1, a / 0.6) : mix(c1, c2, (a - 0.6) / 0.4);
        if (lines > 0.5 && cellH > 5.0 && fract(vv * dims.y) * cellH < 1.0) c *= 0.4;
        gl_FragColor = vec4(c, 1.0);
      }`,
    attributes: {
      position: { buffer: buf, stride: 16, offset: 0 },
      col: { buffer: buf, stride: 16, offset: 8 },
      v: { buffer: buf, stride: 16, offset: 12 },
    },
    uniforms: {
      cells: texture,
      dims: [cols, rows],
      c0: regl.prop<{ c0: number[] }, "c0">("c0"),
      c1: regl.prop<{ c1: number[] }, "c1">("c1"),
      c2: regl.prop<{ c2: number[] }, "c2">("c2"),
      cellH: regl.prop<{ cellH: number }, "cellH">("cellH"),
      lines: regl.prop<{ lines: number }, "lines">("lines"),
    },
    count: regl.prop<{ count: number }, "count">("count"),
    depth: { enable: false },
  });
  return {
    texture,
    upload: (bytes) => texture.subimage({ width: cols, height: rows, data: bytes }),
    draw: ({ w, h, x, y, width, height, groups, gap, ramp, lines }) => {
      const layout = columnLayout(width, groups, gap);
      if (verts.length < layout.length * 24) verts = new Float32Array(layout.length * 24);
      let k = 0;
      // A hairline gap between columns when they are wide enough.
      const inset = layout.length && layout[0]!.x1 - layout[0]!.x0 > 6 && lines ? 1 : 0;
      for (const c of layout) {
        const X0 = ((x + c.x0) / w) * 2 - 1, X1 = ((x + c.x1 - inset) / w) * 2 - 1;
        const Y0 = 1 - (y / h) * 2, Y1 = 1 - ((y + height) / h) * 2;
        for (const [px, py, v] of [[X0, Y0, 0], [X1, Y0, 0], [X0, Y1, 1], [X0, Y1, 1], [X1, Y0, 0], [X1, Y1, 1]] as const) {
          verts[k++] = px; verts[k++] = py; verts[k++] = c.col; verts[k++] = v;
        }
      }
      buf.subdata(verts.subarray(0, k));
      cmd({ c0: ramp[0], c1: ramp[1], c2: ramp[2], cellH: height / rows, lines: lines ? 1 : 0, count: layout.length * 6 });
    },
  };
}
