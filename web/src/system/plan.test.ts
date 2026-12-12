import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { deviceSegments, isPlan, layerMap } from "./plan";

const system = JSON.parse(readFileSync(path.resolve(import.meta.dirname, "../../../docs/contracts/fixtures/rest/system.json"), "utf8")) as {
  llm: { plan: unknown };
  devices: { memory_total_mib: number }[];
};

describe("placement plan", () => {
  const plan = system.llm.plan;
  it("reads the recorded plan", () => {
    expect(isPlan(plan)).toBe(true);
  });
  if (!isPlan(plan)) return;

  it("splits a card's memory into parts that add up to its total", () => {
    const segs = deviceSegments(plan.core, system.devices[0]!.memory_total_mib);
    expect(segs.map((s) => s.key)).toEqual(["other", "reserved", "weights", "kv", "scratch", "margin"]);
    // Sizes are rounded down, so the parts can fall a few MiB short of the card.
    expect(system.devices[0]!.memory_total_mib - segs.reduce((n, s) => n + s.mib, 0)).toBeGreaterThanOrEqual(0);
    expect(system.devices[0]!.memory_total_mib - segs.reduce((n, s) => n + s.mib, 0)).toBeLessThanOrEqual(segs.length);
    expect(deviceSegments(plan.edge, undefined).map((s) => s.key)).toContain("head");
  });

  it("maps every layer to a card, with the loop on the core", () => {
    const m = layerMap(plan);
    expect(m.filter((l) => l.device === "core").length).toBe(12);
    expect(m.filter((l) => l.device === "edge").length).toBe(12);
    expect(m.slice(6, 18).every((l) => l.device === "core" && l.loops)).toBe(true);
    const one = layerMap({ ...plan, edge: { ...plan.core } });
    expect(one.filter((l) => l.device === "core").length).toBe(12);
  });
});
