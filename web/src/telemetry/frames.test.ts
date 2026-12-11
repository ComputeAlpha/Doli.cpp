import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { concatFrames, decodeFrames, f16, FrameError, VISITS, visitLayer } from "./frames";

const fx = path.resolve(import.meta.dirname, "../../../docs/contracts/fixtures/frames");
const index = JSON.parse(readFileSync(path.join(fx, "index.json"), "utf8")) as { file: string; "x-frame-size": number; "x-frame-count": number };
const bin = readFileSync(path.join(fx, index.file));
const buf = () => bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength) as ArrayBuffer;

describe("frame decoder", () => {
  it("decodes the recorded range", () => {
    const f = decodeFrames(buf(), 0, index["x-frame-size"]);
    expect(f.count).toBe(index["x-frame-count"]);
    // Positions advance by one token per frame, and the next token is the following frame's token.
    for (let i = 1; i < f.count; i++) {
      expect(f.pos[i]! - f.pos[i - 1]!).toBe(1);
      expect(f.token[i]).toBe(f.next[i - 1]);
    }
    expect(f.kvRows[0]).toBe(f.pos[0]! + 1);
    // Experts are 0–127, gates are positive weights, stage times are plausible milliseconds.
    expect(Math.max(...f.experts)).toBeLessThan(128);
    expect(f.gates.every((g) => g >= 0 && g < 10)).toBe(true);
    for (let i = 0; i < f.count; i++) {
      const gpu = [0, 1, 2, 3, 4, 5].reduce((s, k) => s + f.stageMs[i * 7 + k]!, 0);
      expect(gpu).toBeGreaterThan(1);
      expect(gpu).toBeLessThan(200);
    }
    // Tier B rows (every 16th) carry residual norms; others are zero.
    const tierB = [...f.flags].filter((x) => x & 1).length;
    expect(tierB).toBeGreaterThanOrEqual(Math.floor(f.count / 16));
    const b = [...f.flags].findIndex((x) => x & 1);
    expect(f.residNorm[b * VISITS]).toBeGreaterThan(0);
  });

  it("concatenates ranges", () => {
    const a = decodeFrames(buf().slice(0, 2000 * 10), 0);
    const b = decodeFrames(buf().slice(2000 * 10, 2000 * 30), 10);
    const all = decodeFrames(buf().slice(0, 2000 * 30), 0);
    const c = concatFrames([a, b]);
    expect(c.count).toBe(30);
    expect([...c.pos]).toEqual([...all.pos]);
    expect([...c.gates]).toEqual([...all.gates]);
  });

  it("rejects a bad magic, a wrong version and a partial frame", () => {
    const x = buf().slice(0, 2000);
    new DataView(x).setUint32(0, 0, true);
    expect(() => decodeFrames(x)).toThrow(FrameError);
    const y = buf().slice(0, 2000);
    new DataView(y).setUint16(4, 2, true);
    expect(() => decodeFrames(y)).toThrow(/version 2/);
    expect(() => decodeFrames(buf().slice(0, 1999))).toThrow(/whole number/);
  });

  it("maps visits to layers and passes, and reads half floats", () => {
    expect(visitLayer(0)).toEqual({ layer: 0, pass: 0 });
    expect(visitLayer(6)).toEqual({ layer: 6, pass: 1 });
    expect(visitLayer(18)).toEqual({ layer: 6, pass: 2 });
    expect(visitLayer(41)).toEqual({ layer: 17, pass: 3 });
    expect(visitLayer(47)).toEqual({ layer: 23, pass: 0 });
    expect(f16(0x3c00)).toBe(1);
    expect(f16(0xc000)).toBe(-2);
    expect(f16(0x3555)).toBeCloseTo(0.3333, 3);
  });
});
