import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { encodeV2Frames, v2LiveFrames } from "../../mock/frames2";
import { qwen4Loop } from "../../mock/profiles";
import type { Schemas } from "../api/client";
import { decodeFrames } from "../telemetry/frames";
import { GridModel } from "./gridModel";
import { columnLayout, visitGroups } from "./layout";
import { framesFromLive } from "./liveBuffer";
import { binLabel, QsaPanel, qsaStats, tierStats, TiersPanel } from "./Qwen4Panels";
import { historyBytes } from "./RoutingGridPanel";
import { stageKeys } from "./ThroughputPanel";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

function withQuery(ui: React.ReactNode, loop: unknown) {
  vi.stubGlobal("fetch", vi.fn(async (url: string) => (url.startsWith("/api/analytics/loop") ? Response.json(loop) : Response.json({ error: { code: "not_found", message: url } }, { status: 404 }))));
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(<QueryClientProvider client={qc}>{ui}</QueryClientProvider>);
}

describe("Qwen4 statistics from version 2 frames", () => {
  const f = decodeFrames(encodeV2Frames(64, { tierBEvery: 16, hostRows: true }));

  it("counts tier hits per layer and the VRAM share", () => {
    const t = tierStats(f)!;
    expect(t.tokens).toBe(64);
    expect(t.coldPerVisit.length).toBe(40);
    const total = Array.from(f.cold).reduce((a, b) => a + b, 0);
    expect(t.coldPerToken).toBeCloseTo(total / 64, 6);
    expect(t.vramShare).toBeCloseTo(1 - total / (64 * 40 * 8), 6);
    expect(tierStats(null)).toBeNull();
  });

  it("averages QSA selection and entropy over Tier B tokens, host rows over all", () => {
    const s = qsaStats(f)!;
    expect(s.tierB).toBe(4);
    expect(s.select.length).toBe(40);
    for (let q = 0; q < 10; q++) expect(s.select.slice(q * 4, q * 4 + 4).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 2);
    expect(s.attnEntropy.length).toBe(160);
    expect(s.hostRows.every((x) => x >= 200)).toBe(true);
    expect(s.kvRowsHost).toBeGreaterThan(0);
  });

  it("names the distance bins", () => {
    const bins = ["4k", "32k", "256k", "1m"];
    expect(bins.map((_, k) => binLabel(bins, k))).toEqual(["within 4K", "4K–32K", "32K–256K", "beyond 256K"]);
  });

  it("turns live version 2 frames into the same columns", () => {
    const live = v2LiveFrames(20, { tierBEvery: 16 }) as unknown as Schemas["LiveFrame"][];
    const lf = framesFromLive(live);
    const stored = decodeFrames(encodeV2Frames(20, { tierBEvery: 16 }));
    expect(lf.version).toBe(2);
    expect(lf.visits).toBe(40);
    expect(Array.from(lf.experts)).toEqual(Array.from(stored.experts));
    expect(Array.from(lf.cold)).toEqual(Array.from(stored.cold));
    expect(lf.qsaSelect[0]).toBeCloseTo(stored.qsaSelect[0]!, 2);
    // A model change: the window keeps the newest version's frames.
    const v1 = { pos: 1, token: 1, skipped: 0, version: 1, experts: Array.from({ length: 48 }, () => [1, 2, 3, 4, 5, 6, 7, 8]) } as Schemas["LiveFrame"];
    expect(framesFromLive([v1, ...live]).count).toBe(20);
    expect(framesFromLive([...live, v1]).visits).toBe(48);
  });
});

describe("routing grid shapes", () => {
  it("sizes the grid, groups and history from the model", () => {
    const m = new GridModel(40, 256, 8);
    const t = decodeFrames(encodeV2Frames(1));
    m.push({ experts: t.experts, gates: t.gates });
    expect(m.heat.reduce((a, b) => a + b, 0)).toBe(40 * 8);
    expect(m.live.length).toBe(40 * 256);
    expect(visitGroups(40, false)).toEqual(new Array(10).fill(4));
    expect(columnLayout(800, visitGroups(40, false), 8).length).toBe(40);
    expect(visitGroups(48, true)).toEqual([6, 12, 12, 12, 6]);
    const counts = new Array(40 * 256).fill(0);
    counts[3 * 256 + 200] = 9;
    const bytes = historyBytes(counts, 40, 256);
    expect(bytes[200 * 40 + 3]).toBe(255);
  });

  it("orders the stage keys present in a breakdown", () => {
    expect(stageKeys({ sample: 1, stage2: 1, stage1: 1, hop_stage12: 1, cpu_experts: 1 }).map((s) => s.key)).toEqual(["stage1", "hop_stage12", "stage2", "cpu_experts", "sample"]);
    expect(stageKeys({ pass1: 1, prefix: 1, odd: 1 }).map((s) => s.key)).toEqual(["prefix", "pass1", "odd"]);
  });
});

describe("Qwen4 panels", () => {
  it("show tier hits and QSA statistics for a source", async () => {
    const f = decodeFrames(encodeV2Frames(64, { tierBEvery: 16 }));
    withQuery(<><TiersPanel frames={f} scope={{}} live={false} /><QsaPanel frames={f} scope={{}} live={false} /></>, qwen4Loop());
    expect(screen.getByLabelText("Tier hits")).toHaveTextContent("64 tokens");
    expect(screen.getByRole("img", { name: "Cold experts per layer" })).toBeInTheDocument();
    expect(screen.getByLabelText("QSA statistics")).toHaveTextContent("4 Tier B tokens");
    expect(screen.getByRole("img", { name: "Selection share by distance per QSA layer" })).toHaveTextContent("L39");
    expect(screen.getByRole("img", { name: /Attention entropy, 10 QSA layers by 16 heads/ }).querySelectorAll("i").length).toBe(160);
    expect(screen.getByLabelText("QSA statistics")).toHaveTextContent("no host reads");
    // The means over runs arrive from /api/analytics/loop.
    expect(await screen.findByText(/in VRAM over 6 runs/)).toBeInTheDocument();
  });

  it("fall back to the means over runs without frames", async () => {
    withQuery(<QsaPanel frames={null} scope={{}} live={false} />, qwen4Loop());
    expect(await screen.findByText(/mean over 6 runs \(/)).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "Selection share by distance per QSA layer" })).toBeInTheDocument();
  });
});
