import { readFileSync } from "node:fs";
import path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError } from "./client";
import { readEvents, sendMessage, type RawEvent } from "./sse";

const fixtures = path.resolve(import.meta.dirname, "../../../docs/contracts/fixtures");

function streamOf(chunks: string[]): ReadableStream<Uint8Array> {
  const enc = new TextEncoder();
  return new ReadableStream({
    start(c) {
      for (const ch of chunks) c.enqueue(enc.encode(ch));
      c.close();
    },
  });
}
async function collect(s: ReadableStream<Uint8Array>): Promise<RawEvent[]> {
  const out: RawEvent[] = [];
  for await (const e of readEvents(s)) out.push(e);
  return out;
}

describe("readEvents", () => {
  it("parses a recorded chat stream, skipping keep-alives", async () => {
    const text = readFileSync(path.join(fixtures, "sse/chat-adhoc.sse"), "utf8");
    const events = await collect(streamOf([text]));
    expect(events[0]?.event).toBe("queue");
    expect(events.at(-1)?.event).toBe("done");
    const answer = events.filter((e) => e.event === "token").map((e) => (e.data as { text: string }).text).join("");
    expect(answer.length).toBeGreaterThan(20);
  });

  it("gives the same events however the bytes are split", async () => {
    const text = readFileSync(path.join(fixtures, "sse/chat-project.sse"), "utf8");
    const whole = await collect(streamOf([text]));
    const pieces: string[] = [];
    for (let i = 0; i < text.length; i += 7) pieces.push(text.slice(i, i + 7));
    expect(await collect(streamOf(pieces))).toEqual(whole);
  });

  it("splits a multi-byte character across chunks correctly", async () => {
    const bytes = new TextEncoder().encode('event: token\ndata: {"text":"é—✓"}\n\n');
    const s = new ReadableStream<Uint8Array>({
      start(c) {
        for (const b of bytes) c.enqueue(new Uint8Array([b]));
        c.close();
      },
    });
    expect(await collect(s)).toEqual([{ event: "token", data: { text: "é—✓" } }]);
  });

  it("handles CRLF, comments, unknown events and a missing final blank line", async () => {
    const events = await collect(
      streamOf([": keep-alive\r\n\r\nevent: future_thing\r\ndata: {\"x\":1}\r\n\r\n", "event: done\ndata: {\"a\":2}"]),
    );
    expect(events).toEqual([
      { event: "future_thing", data: { x: 1 } },
      { event: "done", data: { a: 2 } },
    ]);
  });
});

describe("sendMessage", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("returns the job id and only the chat events, ending at done", async () => {
    const text = "event: queue\ndata: {\"job_id\":7,\"position\":0,\"waiting\":0}\n\nevent: novel\ndata: {}\n\nevent: done\ndata: {\"job_id\":7}\n\nevent: token\ndata: {\"text\":\"after\"}\n\n";
    vi.stubGlobal("fetch", vi.fn(async () => new Response(streamOf([text]), { status: 200, headers: { "X-Job-Id": "7", "X-User-Message-Id": "70" } })));
    const t = await sendMessage(1, { content: "hi" });
    expect(t.jobId).toBe(7);
    expect(t.userMessageId).toBe(70);
    const names: string[] = [];
    for await (const e of t.events) names.push(e.event);
    expect(names).toEqual(["queue", "done"]);
  });

  it("rejects with the contract error before the stream starts", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Response.json({ error: { code: "chat_busy", message: "busy" } }, { status: 409 })));
    await expect(sendMessage(1, { content: "hi" })).rejects.toMatchObject({ status: 409, code: "chat_busy" });
    await expect(sendMessage(1, { content: "hi" })).rejects.toBeInstanceOf(ApiError);
  });
});
