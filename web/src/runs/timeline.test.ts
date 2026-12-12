import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { decodeFrames } from "../telemetry/frames";
import { binTimeline, scaleTop, tokenMs } from "./timeline";

const bin = readFileSync(path.resolve(import.meta.dirname, "../../../docs/contracts/fixtures/frames/run-adhoc-0-128.bin"));
const frames = decodeFrames(bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength) as ArrayBuffer);

describe("token timeline", () => {
  it("keeps one column per token when there is room", () => {
    const b = binTimeline(frames, 500);
    expect(b.length).toBe(128);
    expect(b[5]!.total).toBeCloseTo(tokenMs(frames, 5).total, 5);
  });

  it("bins by the slowest token, and covers every token once", () => {
    const b = binTimeline(frames, 50);
    expect(b.length).toBeLessThanOrEqual(50);
    expect(b[0]!.from).toBe(0);
    expect(b.at(-1)!.to).toBe(127);
    for (let i = 1; i < b.length; i++) expect(b[i]!.from).toBe(b[i - 1]!.to + 1);
    for (const x of b) {
      for (let i = x.from; i <= x.to; i++) expect(tokenMs(frames, i).total).toBeLessThanOrEqual(x.total + 1e-9);
    }
    expect(b.some((x) => x.tierB)).toBe(true);
  });

  it("scales to the bulk of the tokens", () => {
    const b = binTimeline(frames, 500);
    const top = scaleTop(b);
    const med = b.map((x) => x.total).sort((p, q) => p - q)[64]!;
    expect(top).toBeGreaterThan(med);
  });
});
