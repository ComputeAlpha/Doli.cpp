/// <reference lib="webworker" />
import { decodeFrames, transferables } from "./frames";

export interface DecodeRequest { id: number; buf: ArrayBuffer; start: number; frameSize: number }
export type DecodeReply = { id: number; ok: true; frames: ReturnType<typeof decodeFrames> } | { id: number; ok: false; error: string };

self.onmessage = (e: MessageEvent<DecodeRequest>) => {
  const { id, buf, start, frameSize } = e.data;
  try {
    const frames = decodeFrames(buf, start, frameSize);
    (self as unknown as Worker).postMessage({ id, ok: true, frames } satisfies DecodeReply, transferables(frames));
  } catch (err) {
    (self as unknown as Worker).postMessage({ id, ok: false, error: (err as Error).message } satisfies DecodeReply);
  }
};
