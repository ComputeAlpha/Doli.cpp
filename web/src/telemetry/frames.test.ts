import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { encodeV2Frames, toHalf } from "../../mock/frames2";
import { concatFrames, decodeFrames, f16, FrameError, qsaLayer, stagesOf, VISITS, visitLayer } from "./frames";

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
    new DataView(y).setUint16(4, 3, true);
    expect(() => decodeFrames(y)).toThrow(/version 3/);
    const mixed = buf().slice(0, 4000);
    new DataView(mixed).setUint16(2000 + 4, 2, true);
    expect(() => decodeFrames(mixed)).toThrow(/version 2 among version 1/);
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

describe("frame decoder, version 2 (Qwen4)", () => {
  /** One frame written at the offsets engine/telemetry/frame.h asserts for TokenFrameV2. */
  function handMade(tierB: boolean): ArrayBuffer {
    const b = new ArrayBuffer(2000);
    const dv = new DataView(b);
    const u8 = new Uint8Array(b);
    dv.setUint32(0, 0x464c4f44, true);
    dv.setUint16(4, 2, true);
    dv.setUint16(6, tierB ? 1 : 0, true);
    dv.setBigInt64(8, 70_000n, true);
    dv.setInt32(16, 11, true);
    dv.setInt32(20, 12, true);
    u8[24] = 2; u8[25] = 1; u8[26] = 1; u8[27] = 3;
    dv.setUint16(28, 9, true);
    dv.setUint16(30, 1, true); // model tag
    for (let s = 0; s < 7; s++) dv.setFloat32(32 + s * 4, s + 0.5, true);
    dv.setFloat32(60, 0.25, true);
    dv.setFloat32(68, 30, true);
    for (let v = 0; v < 40; v++) for (let k = 0; k < 8; k++) {
      u8[72 + v * 8 + k] = (v * 8 + k) % 256;
      dv.setUint16(392 + (v * 8 + k) * 2, 0x3800, true); // 0.5
    }
    for (let v = 0; v < 40; v++) dv.setUint16(1032 + v * 2, 0x4000, true); // 2.0
    for (let v = 0; v < 40; v++) u8[1112 + v] = v % 5;
    for (let q = 0; q < 10; q++) dv.setUint32(1152 + q * 4, 100 + q, true);
    for (let v = 0; v < 40; v++) dv.setFloat32(1192 + v * 4, 10 + v, true);
    for (let k = 0; k < 160; k++) dv.setUint16(1352 + k * 2, 0x3c00, true); // 1.0
    for (let q = 0; q < 10; q++) [0.5, 0.25, 0.125, 0.125].forEach((x, k) => dv.setUint16(1672 + (q * 4 + k) * 2, toHalf(x), true));
    dv.setBigInt64(1752, 280_000n, true);
    dv.setBigInt64(1760, 420_000n, true);
    dv.setBigInt64(1992, 70_001n, true);
    return b;
  }

  it("reads every field at its offset", () => {
    const f = decodeFrames(handMade(true), 5);
    expect(f.version).toBe(2);
    expect(f.visits).toBe(40);
    expect(f.start).toBe(5);
    expect(f.pos[0]).toBe(70_000);
    expect([f.token[0], f.next[0], f.mtpLen[0], f.mtpAccepted[0], f.mtpRow[0], f.t2Layers[0], f.kvHostBlocks[0]]).toEqual([11, 12, 2, 1, 1, 3, 9]);
    expect(Array.from(f.stageMs)).toEqual([0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5]);
    expect(f.hopMs[0]).toBe(0.25);
    expect(f.experts.length).toBe(320);
    expect(f.experts[319]).toBe(319 % 256);
    expect(f.gates.every((g) => g === 0.5)).toBe(true);
    expect(f.routerEntropy.length).toBe(40);
    expect(f.routerEntropy.every((x) => x === 2)).toBe(true);
    expect(Array.from(f.cold.subarray(0, 6))).toEqual([0, 1, 2, 3, 4, 0]);
    expect(Array.from(f.qsaHostRows)).toEqual([100, 101, 102, 103, 104, 105, 106, 107, 108, 109]);
    expect(f.residNorm[39]).toBe(49);
    expect(f.attnEntropy.length).toBe(160);
    expect(f.attnEntropy.every((x) => x === 1)).toBe(true);
    expect(Array.from(f.qsaSelect.subarray(36, 40))).toEqual([0.5, 0.25, 0.125, 0.125]);
    expect(f.kvRowsVram[0]).toBe(280_000);
    expect(f.kvRowsHost[0]).toBe(420_000);
    expect(f.kvRows[0]).toBe(70_001);
    expect(f.loopDelta.length).toBe(0);
  });

  it("leaves Tier B fields at zero on other tokens", () => {
    const f = decodeFrames(handMade(false));
    expect(f.residNorm.every((x) => x === 0)).toBe(true);
    expect(f.qsaSelect.every((x) => x === 0)).toBe(true);
    expect(f.kvRowsVram[0]).toBe(0);
    expect(f.cold[1]).toBe(1); // Tier A
  });

  it("decodes the mock's frames and concatenates version 2 ranges", () => {
    const buf = encodeV2Frames(40, { pos0: 100, tierBEvery: 16 });
    const all = decodeFrames(buf);
    expect(all.count).toBe(40);
    for (let i = 1; i < 40; i++) expect(all.pos[i]! - all.pos[i - 1]!).toBe(1);
    expect(Math.max(...all.experts)).toBeLessThan(256);
    for (let i = 0; i < 40; i++) {
      let s = 0;
      for (let k = 0; k < 8; k++) s += all.gates[i * 320 + k]!;
      expect(s).toBeCloseTo(1, 2); // renormalised top-8
    }
    expect([...all.flags].filter((x) => x & 1).length).toBe(3);
    const c = concatFrames([decodeFrames(buf.slice(0, 2000 * 15), 0), decodeFrames(buf.slice(2000 * 15), 15)]);
    expect(c.version).toBe(2);
    expect(c.visits).toBe(40);
    expect([...c.cold]).toEqual([...all.cold]);
    expect([...c.qsaSelect]).toEqual([...all.qsaSelect]);
    const v1 = decodeFrames(bin.buffer.slice(bin.byteOffset, bin.byteOffset + 2000) as ArrayBuffer);
    expect(() => concatFrames([v1, all])).toThrow(FrameError);
  });

  it("names visits and stages per version", () => {
    expect(visitLayer(33, 2)).toEqual({ layer: 33, pass: 0 });
    expect(qsaLayer(0)).toBe(3);
    expect(qsaLayer(9)).toBe(39);
    expect(stagesOf(2)[0]).toBe("stage 1");
    expect(stagesOf(1)[1]).toBe("pass 1");
  });
});
