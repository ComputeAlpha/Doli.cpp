import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { decodeFrames } from "../telemetry/frames";
import { GridModel, syntheticToken } from "./gridModel";
import { graphLayout } from "./forceLayout";
import { columnAt, columnLayout, VISIT_GROUPS } from "./layout";
import { loopImages } from "./LoopPanel";
import { framesFromLive, LiveWindow } from "./liveBuffer";

const fx = path.resolve(import.meta.dirname, "../../../docs/contracts/fixtures");

describe("column layout", () => {
  it("lays the 48 visits out in five groups with gaps, and hit-tests them", () => {
    const l = columnLayout(1000, VISIT_GROUPS, 8);
    expect(l.length).toBe(48);
    expect(l.at(-1)!.x1).toBeCloseTo(1000, 6);
    expect(l[6]!.x0 - l[5]!.x1).toBeCloseTo(8, 6);
    expect(columnAt(l, (l[20]!.x0 + l[20]!.x1) / 2)).toBe(20);
    expect(columnAt(l, l[5]!.x1 + 4)).toBeNull(); // in a gap
    expect(columnAt(l, -1)).toBeNull();
  });
});

describe("routing grid model", () => {
  it("lights the routed experts and decays them", () => {
    const m = new GridModel();
    const t = syntheticToken(3);
    m.push(t);
    const e = t.experts[0]!;
    expect(m.live[e * 48 + 0]).toBeGreaterThan(0.3);
    expect(m.heat.reduce((a, b) => a + b, 0)).toBe(48 * 8); // every routed slot counts once
    const before = m.live[e * 48]!;
    m.decay(0.35);
    expect(m.live[e * 48]).toBeCloseTo(before / 2, 5);
    expect(m.pack("heat").some((b) => b === 255)).toBe(true);
  });
});

describe("live window", () => {
  it("turns live frames into the same columns as stored frames", () => {
    const sse = readFileSync(path.join(fx, "sse/live.sse"), "utf8");
    const live = [...sse.matchAll(/event: frame\ndata: (.*)\n/g)].map((m) => JSON.parse(m[1]!) as Parameters<typeof framesFromLive>[0][number]);
    expect(live.length).toBeGreaterThan(5);
    const f = framesFromLive(live);
    expect(f.count).toBe(live.length);
    expect(f.pos[0]).toBe(live[0]!.pos);
    expect(f.experts[8]).toBe(live[0]!.experts[1]![0]);
    expect(f.stageMs[1]).toBeCloseTo(live[0]!.stage_ms![1]!, 5);
    const w = new LiveWindow();
    for (let i = 0; i < 700; i++) w.push({ ...live[i % live.length]!, skipped: 2 });
    expect(w.frames().count).toBe(600);
    expect(w.sampling()).toBeCloseTo(3, 5);
  });

  it("decodes the same token the same way from either source", () => {
    const bin = readFileSync(path.join(fx, "frames/run-adhoc-0-128.bin"));
    const stored = decodeFrames(bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength) as ArrayBuffer);
    const asLive = framesFromLive([{
      pos: stored.pos[0]!, token: stored.token[0]!, next: stored.next[0]!, flags: stored.flags[0]!, skipped: 0,
      experts: Array.from({ length: 48 }, (_, v) => Array.from(stored.experts.subarray(v * 8, v * 8 + 8))),
      gates: Array.from({ length: 48 }, (_, v) => Array.from(stored.gates.subarray(v * 8, v * 8 + 8))),
      stage_ms: Array.from(stored.stageMs.subarray(0, 7)), hop_ms: Array.from(stored.hopMs.subarray(0, 2)), kv_rows: stored.kvRows[0]!,
    }]);
    expect(Array.from(asLive.experts)).toEqual(Array.from(stored.experts.subarray(0, 384)));
    expect(Array.from(asLive.gates)).toEqual(Array.from(stored.gates.subarray(0, 384)));
  });
});

describe("expert graph layout", () => {
  it("is deterministic, keeps linked experts inside and the rest on the ring", () => {
    const edges: [number, number, number][] = [[1, 2, 10], [2, 3, 5], [3, 1, 2], [10, 11, 7]];
    const counts = Array.from({ length: 128 }, (_, i) => i % 7);
    const a = graphLayout(128, edges, counts);
    expect(Array.from(a)).toEqual(Array.from(graphLayout(128, edges, counts)));
    const r = (e: number) => Math.hypot(a[e * 2]! - 0.5, a[e * 2 + 1]! - 0.5);
    for (const e of [1, 2, 3, 10, 11]) expect(r(e)).toBeLessThanOrEqual(0.3601);
    for (const e of [0, 50, 127]) expect(r(e)).toBeCloseTo(0.47, 5);
  });
});

describe("loop view", () => {
  it("takes Tier B tokens only and fills the width", () => {
    const bin = readFileSync(path.join(fx, "frames/run-adhoc-0-128.bin"));
    const f = decodeFrames(bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength) as ArrayBuffer);
    const tierB = [...f.flags].filter((x) => x & 1).length;
    const img = loopImages(f, false);
    expect(img.tokens).toBe(tierB);
    expect(img.a[0]).toBeGreaterThan(0); // the first column is used
    expect(Math.max(...img.a.subarray(0, 240))).toBe(255); // each layer reaches its own maximum
    expect(loopImages(null, false).tokens).toBe(0);
  });
});
