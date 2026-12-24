import { describe, expect, it } from "vitest";
import { mergeSettings } from "../../mock/control";
import { modelInfo, PROFILES, profileSettings, QWEN4, INKLING } from "../../mock/profiles";
import settings from "../../../docs/contracts/fixtures/rest/settings.json";
import { fieldError, generalGroups, getPath, setPath, type Field } from "../settings/fields";
import {
  effortChoices, hasCap, imageMaxTokens, kvChoices, modeCtx, modeNames, modelLabel, nextMode, shapeOf, shortLabel, spelledCtx, type ModelInfo,
} from "./model";

const qwen4 = modelInfo(PROFILES[QWEN4], "256k") as unknown as ModelInfo;
const inkling = modelInfo(PROFILES[INKLING], "64k") as unknown as ModelInfo;
const field = (m: ModelInfo | undefined, path: string) => generalGroups(m).flatMap((g) => g.fields).find((f) => f.path === path);

describe("capabilities from /api/system model", () => {
  it("offers Qwen4's modes, KV precision and efforts", () => {
    expect(modeNames(qwen4)).toEqual(["64k", "256k", "1m"]);
    expect(kvChoices(qwen4)).toEqual(["auto"]);
    expect(effortChoices(qwen4)).toEqual(["off", "low", "high", "xhigh"]);
    expect(modeCtx(qwen4, "1m")).toBe(1_048_576);
    expect(nextMode(qwen4, "64k")).toBe("256k");
    expect(nextMode(qwen4, "1m")).toBeUndefined();
    expect(imageMaxTokens(qwen4)).toBe(2116);
    expect(shapeOf(qwen4)).toMatchObject({ visits: 40, experts: 256, topk: 8, layers: 40, loop: false, version: 2 });
  });

  it("offers Inkling's, and falls back to them on an older server", () => {
    for (const m of [inkling, undefined]) {
      expect(modeNames(m)).toEqual(["32k", "64k", "128k"]);
      expect(kvChoices(m)).toEqual(["auto", "f16", "q8_0"]);
      expect(effortChoices(m)).toContain("max");
      expect(nextMode(m, "64k")).toBe("128k");
      expect(shapeOf(m)).toMatchObject({ visits: 48, experts: 128, loop: true, version: 1 });
    }
    expect(spelledCtx("32k")).toBe(32768);
  });

  it("reads capabilities; unknown before the engine is ready means yes", () => {
    expect(hasCap(qwen4, "vision")).toBe(true);
    expect(hasCap({ ...qwen4, capabilities: { vision: false, drafter: false } }, "vision")).toBe(false);
    expect(hasCap({ ...qwen4, capabilities: {} }, "drafter")).toBe(true);
    expect(modelLabel(qwen4, INKLING)).toBe("Inkling 2 Mini");
    expect(shortLabel(qwen4, QWEN4)).toBe("Qwen4");
    expect(modelLabel(qwen4, null)).toBe("—");
  });
});

describe("settings form for the served model", () => {
  it("takes its choices and the image cap from the model", () => {
    expect((field(qwen4, "context_mode") as Field & { options: string[] }).options).toEqual(["64k", "256k", "1m"]);
    expect((field(qwen4, "kv_precision") as Field & { options: string[] }).options).toEqual(["auto"]);
    expect((field(qwen4, "reasoning_effort.think_harder") as Field & { options: string[] }).options).toEqual(["off", "low", "high", "xhigh"]);
    expect((field(qwen4, "vision.max_image_tokens") as Field & { max: number }).max).toBe(2116);
    expect((field(inkling, "vision.max_image_tokens") as Field & { max: number }).max).toBe(4096);
  });

  it("hides the drafter and image fields without the capability", () => {
    const bare = { ...qwen4, capabilities: { vision: false, drafter: false } } as ModelInfo;
    expect(field(bare, "drafter")).toBeUndefined();
    expect(field(bare, "vision.max_image_tokens")).toBeUndefined();
    expect(field(qwen4, "drafter")).toBeDefined();
  });

  it("checks values like the server does for each profile", () => {
    const eff = field(qwen4, "reasoning_effort.adhoc")!;
    expect(fieldError(eff, "medium")).toMatch(/off, low, high, xhigh/);
    expect(fieldError(eff, 0.5)).toMatch(/must be/);
    expect(fieldError(field(inkling, "reasoning_effort.adhoc")!, 0.5)).toBeNull();
    expect(fieldError(field(qwen4, "context_mode")!, "128k")).toMatch(/must be/);
    const q4 = profileSettings(PROFILES[QWEN4], settings);
    expect(getPath(q4, "sampler.top_k")).toBe(20);
    expect(getPath(q4, "vision.max_image_tokens")).toBe(2116);
    const ok = (path: string, v: unknown, p = PROFILES[QWEN4]) => {
      try { mergeSettings(q4, setPath({}, path, v), "", p); return true; } catch { return false; }
    };
    expect(ok("context_mode", "1m")).toBe(true);
    expect(ok("context_mode", "128k")).toBe(false);
    expect(ok("kv_precision", "q8_0")).toBe(false);
    expect(ok("vision.max_image_tokens", 2116)).toBe(true);
    expect(ok("vision.max_image_tokens", 2117)).toBe(false);
    expect(ok("reasoning_effort.adhoc", "medium")).toBe(false);
    expect(ok("reasoning_effort.adhoc", "medium", PROFILES[INKLING])).toBe(true);
  });
});
