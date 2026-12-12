// One shared GET /api/live connection for the whole app (frontend.md §5).
// Views call useLive() while mounted; the connection closes when none do.
// Frames go to listeners rather than into React state, so a 30 fps feed
// does not re-render the tree.

import { useEffect } from "react";
import { create } from "zustand";
import type { Schemas } from "../api/client";

type Frame = Schemas["LiveFrame"];
type FrameListener = (f: Frame) => void;

export type LiveConn = "idle" | "connecting" | "open" | "error";

interface LiveState {
  conn: LiveConn;
  stats: Schemas["LiveStats"] | null;
  frames: number;
  lastFrame: Frame | null;
}

export const useLiveStore = create<LiveState>(() => ({ conn: "idle", stats: null, frames: 0, lastFrame: null }));

let source: EventSource | null = null;
let users = 0;
let closeTimer: ReturnType<typeof setTimeout> | undefined;
const listeners = new Set<FrameListener>();
let lastFramePublish = 0;
let frameCount = 0;

function open() {
  if (source) return;
  useLiveStore.setState({ conn: "connecting" });
  const es = new EventSource("/api/live");
  source = es;
  es.onopen = () => useLiveStore.setState({ conn: "open" });
  // EventSource reconnects on its own after an error; keep showing the state.
  es.onerror = () => useLiveStore.setState({ conn: es.readyState === EventSource.CLOSED ? "error" : "connecting" });
  es.addEventListener("stats", (m) => {
    useLiveStore.setState({ conn: "open", stats: JSON.parse((m as MessageEvent<string>).data) as Schemas["LiveStats"] });
  });
  es.addEventListener("frame", (m) => {
    const f = JSON.parse((m as MessageEvent<string>).data) as Frame;
    frameCount += 1 + f.skipped;
    for (const l of listeners) l(f);
    // React state gets at most 4 updates a second.
    const now = performance.now();
    if (now - lastFramePublish > 250) {
      lastFramePublish = now;
      useLiveStore.setState({ frames: frameCount, lastFrame: f });
    }
  });
}

function close() {
  source?.close();
  source = null;
  useLiveStore.setState({ conn: "idle" });
}

/** Keeps the live feed open while the calling component is mounted. */
export function useLive(onFrame?: FrameListener) {
  useEffect(() => {
    users++;
    clearTimeout(closeTimer);
    open();
    if (onFrame) listeners.add(onFrame);
    return () => {
      if (onFrame) listeners.delete(onFrame);
      users--;
      // Short grace period so a route change does not reconnect.
      if (users === 0) closeTimer = setTimeout(close, 2_000);
    };
  }, [onFrame]);
}
