import { describe, expect, it } from "vitest";
import { mergeSettings } from "../../mock/control";
import { ALL_FIELDS, diffPatch, fieldError, getPath, setPath } from "./fields";
import { diffStats, lineDiff } from "./diff";
import settings from "../../../docs/contracts/fixtures/rest/settings.json";

describe("settings fields", () => {
  it("every field exists in the recorded settings", () => {
    for (const f of ALL_FIELDS) expect(getPath(settings, f.path), f.path).not.toBeUndefined();
  });

  it("ranges agree with the server's checks (as ported to the mock)", () => {
    for (const f of ALL_FIELDS) {
      if (f.kind !== "number" && f.kind !== "int") continue;
      const ok = (v: number) => {
        try { mergeSettings(settings, setPath({}, f.path, v)); return true; } catch { return false; }
      };
      expect(ok(f.min), `${f.path} min`).toBe(true);
      expect(ok(f.max), `${f.path} max`).toBe(true);
      expect(ok(f.min - 1), `${f.path} below`).toBe(false);
      expect(ok(f.max + 1), `${f.path} above`).toBe(false);
      expect(fieldError(f, f.max + 1)).toMatch(/must be in/);
    }
  });

  it("sends only what changed, nested", () => {
    let d = setPath(settings, "sampler.temperature", 0.6);
    d = setPath(d, "retrieval.auto", false);
    d = setPath(d, "drafter", null); // unchanged
    expect(diffPatch(settings, d)).toEqual({ sampler: { temperature: 0.6 }, retrieval: { auto: false } });
    expect(diffPatch(settings, settings)).toEqual({});
  });
});

describe("prompt diff", () => {
  it("marks added and removed lines, keeping both numberings", () => {
    const d = lineDiff("a\nb\nc\nd", "a\nc\nx\nd\ne");
    expect(d.map((l) => `${l.op[0]}${l.text}`)).toEqual(["sa", "db", "sc", "ax", "sd", "ae"]);
    expect(diffStats(d)).toEqual({ added: 2, removed: 1 });
    expect(d.find((l) => l.text === "d")).toMatchObject({ a: 4, b: 4 });
    expect(lineDiff("", "")).toEqual([{ op: "same", text: "", a: 1, b: 1 }]);
  });
});
