// regl lifecycle for dashboard canvases (P3-a: regl, decided by the M3.4
// spike). One context per canvas; the drawing buffer follows the CSS size
// × devicePixelRatio; a lost context is reported rather than thrown.

import createREGL, { type Regl } from "regl";
import { useEffect, useRef, useState } from "react";

export interface GlView<T> {
  /** Called once with a fresh context; returns the view's draw state. */
  init: (regl: Regl) => T;
  /** Draws a frame. `w`, `h` are drawing-buffer pixels; `dpr` the ratio. */
  draw: (s: T, regl: Regl, w: number, h: number, dpr: number) => void;
}

export interface GlHandle {
  /** Ask for a redraw on the next animation frame. */
  invalidate: () => void;
  /** Frames drawn in the last second (for the fps readout and the performance test). */
  fps: () => number;
}

/**
 * Binds a view to a canvas. Draws when invalidated, or every animation frame
 * while `animate` is true. Pauses while the canvas is off screen or the tab
 * is hidden.
 */
export function useGl<T>(canvas: React.RefObject<HTMLCanvasElement | null>, view: GlView<T>, animate: boolean, deps: unknown[] = []) {
  const [lost, setLost] = useState<string | null>(null);
  const handle = useRef<GlHandle>({ invalidate: () => {}, fps: () => 0 });
  const viewRef = useRef(view);
  viewRef.current = view;
  const animRef = useRef(animate);
  animRef.current = animate;

  useEffect(() => {
    const c = canvas.current;
    if (!c) return;
    let regl: Regl;
    try {
      regl = createREGL({ canvas: c, attributes: { antialias: true, alpha: false, preserveDrawingBuffer: false }, optionalExtensions: ["OES_standard_derivatives", "ANGLE_instanced_arrays"] });
    } catch (e) {
      setLost(`WebGL is not available: ${(e as Error).message}`);
      return;
    }
    const state = viewRef.current.init(regl);
    let raf = 0;
    let dirty = true;
    let visible = true;
    const stamps: number[] = [];
    const onLost = (e: Event) => { e.preventDefault(); setLost("The WebGL context was lost (driver reset or too many contexts). Reload the page to restore this view."); };
    c.addEventListener("webglcontextlost", onLost);
    const resize = () => {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.round(c.clientWidth * dpr));
      const h = Math.max(1, Math.round(c.clientHeight * dpr));
      if (c.width !== w || c.height !== h) { c.width = w; c.height = h; dirty = true; }
    };
    const ro = new ResizeObserver(() => { resize(); schedule(); });
    ro.observe(c);
    const io = new IntersectionObserver(([e]) => { visible = !!e?.isIntersecting; schedule(); });
    io.observe(c);
    const frame = (now: number) => {
      raf = 0;
      if (!visible || document.hidden) return;
      resize();
      regl.poll();
      viewRef.current.draw(state, regl, c.width, c.height, Math.min(window.devicePixelRatio || 1, 2));
      dirty = false;
      stamps.push(now);
      while (stamps.length && now - stamps[0]! > 1000) stamps.shift();
      if (animRef.current) schedule();
    };
    function schedule() { if (!raf) raf = requestAnimationFrame(frame); }
    const onVis = () => schedule();
    document.addEventListener("visibilitychange", onVis);
    handle.current = { invalidate: () => { dirty = true; schedule(); }, fps: () => stamps.length };
    schedule();
    void dirty;
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      io.disconnect();
      document.removeEventListener("visibilitychange", onVis);
      c.removeEventListener("webglcontextlost", onLost);
      regl.destroy();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);

  // Restart the loop when animation turns on.
  useEffect(() => { if (animate) handle.current.invalidate(); }, [animate]);
  return { handle, lost };
}

/** Pixels → clip space for a quad list: [x0, y0, x1, y1] rectangles in buffer pixels, y down. */
export function rectsToTriangles(rects: Float32Array | number[], count: number, w: number, h: number, out?: Float32Array): Float32Array {
  const a = out && out.length >= count * 12 ? out : new Float32Array(count * 12);
  for (let i = 0; i < count; i++) {
    const x0 = (rects[i * 4]! / w) * 2 - 1, x1 = (rects[i * 4 + 2]! / w) * 2 - 1;
    const y0 = 1 - (rects[i * 4 + 1]! / h) * 2, y1 = 1 - (rects[i * 4 + 3]! / h) * 2;
    a.set([x0, y0, x1, y0, x0, y1, x0, y1, x1, y0, x1, y1], i * 12);
  }
  return a;
}
