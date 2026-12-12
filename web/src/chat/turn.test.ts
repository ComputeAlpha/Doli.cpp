import { readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import type { Schemas } from "../api/client";
import { isChatEvent, readEvents, type ChatEvent } from "../api/sse";
import { linkCitations } from "./Markdown";
import { applyEvent, describePhase, emptyTurn, finalAnswer, fromMessages, type TurnView } from "./turn";

const fx = path.resolve(import.meta.dirname, "../../../docs/contracts/fixtures");
const messages = (f: string) => (JSON.parse(readFileSync(path.join(fx, "rest", f), "utf8")) as { messages: Schemas["Message"][] }).messages;

async function replay(file: string): Promise<{ turn: TurnView; phases: string[] }> {
  const text = readFileSync(path.join(fx, "sse", file), "utf8");
  const body = new Response(text).body!;
  let turn = emptyTurn("t", "q");
  const phases: string[] = [];
  for await (const e of readEvents(body)) {
    if (!isChatEvent(e)) continue;
    turn = applyEvent(turn, e as ChatEvent);
    const p = describePhase(turn);
    if (p && phases.at(-1) !== p) phases.push(p);
  }
  return { turn, phases };
}

function shape(t: TurnView) {
  return t.rounds.map((r) => ({ round: r.round, tools: r.tools.map((c) => [c.id, c.name, c.result?.ok]) }));
}

describe("turn model", () => {
  it("a streamed project turn matches the same turn read back from storage", async () => {
    const { turn: live, phases } = await replay("chat-project.sse");
    const stored = fromMessages(messages("messages-project.json"));
    const first = stored[0]!;
    expect(first.kind).toBe("turn");
    if (first.kind !== "turn") return;

    expect(live.status).toBe("complete");
    expect(live.stopReason).toBe("stop");
    expect(shape(live)).toEqual(shape(first.turn));
    expect(finalAnswer(live)).toBe(finalAnswer(first.turn));
    expect(finalAnswer(live)).toContain("€96.12");
    expect(live.cited.map((p) => p.id).sort()).toEqual(first.turn.cited.map((p) => p.id).sort());
    // Every citation in the answer resolves to a passage the turn retrieved.
    for (const [, id] of finalAnswer(live).matchAll(/\[(\d+:\d+)\]/g)) expect(live.passages[id!]).toBeDefined();
    // Round 0 is the automatic retrieval, with its timings.
    expect(live.rounds[0]?.tools[0]?.auto).toBe(true);
    expect(live.retrieval?.state).toBe("retrieved");
    expect(live.stats?.turn?.rounds).toBeGreaterThan(1);
    expect(live.rounds.every((r) => r.tools.every((c) => !c.running))).toBe(true);
    expect(phases).toContain("Searching the project's documents");
    expect(phases.some((p) => p.startsWith("Running rag_search"))).toBe(true);
  });

  it("an ad hoc turn has reasoning and an answer in round 1", async () => {
    const { turn } = await replay("chat-adhoc.sse");
    const stored = fromMessages(messages("messages-adhoc.json"));
    expect(turn.rounds.map((r) => r.round)).toEqual([1]);
    expect(turn.rounds[0]!.reasoning.length).toBeGreaterThan(50);
    expect(stored[0]?.kind === "turn" && finalAnswer(stored[0].turn)).toBe(finalAnswer(turn));
    expect(turn.pieces).toBeGreaterThan(100);
  });

  it("a cancelled turn ends cancelled", async () => {
    const { turn } = await replay("chat-cancelled.sse");
    expect(turn.status).toBe("cancelled");
    expect(turn.stopReason).toBe("cancelled");
    expect(describePhase(turn)).toBeNull();
  });

  it("groups two stored turns, with tool results attached to their calls", () => {
    const items = fromMessages(messages("messages-project.json"));
    expect(items).toHaveLength(2);
    for (const it of items) {
      if (it.kind !== "turn") throw new Error("expected turns");
      for (const r of it.turn.rounds) for (const c of r.tools) expect(c.result).toBeDefined();
      expect(it.turn.cited.length).toBeGreaterThan(0);
    }
  });

  it("an error event ends the turn with its code", () => {
    let t = emptyTurn("t", "q");
    t = applyEvent(t, { event: "status", data: { state: "prefill", prompt_tokens: 10 } });
    t = applyEvent(t, { event: "error", data: { code: "context_overflow", message: "too long", job_id: 1, user_message_id: 5, message_id: null } });
    expect(t.status).toBe("error");
    expect(t.error?.code).toBe("context_overflow");
    expect(t.user.id).toBe(5);
  });
});

describe("linkCitations", () => {
  it("links citation ids outside code only", () => {
    expect(linkCitations("Costs €96 [8:1][5:2].")).toBe("Costs €96 [8:1](cite:8:1)[5:2](cite:5:2).");
    expect(linkCitations("`a[1:2]` and\n```\nx[3:4]\n```\n[3:4]")).toBe("`a[1:2]` and\n```\nx[3:4]\n```\n[3:4](cite:3:4)");
  });
});
