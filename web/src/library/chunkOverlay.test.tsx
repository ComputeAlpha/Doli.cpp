import { render } from "@testing-library/react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { describe, expect, it } from "vitest";
import { blankFrontMatter, parseLines, rehypeChunkOverlay } from "./chunkOverlay";

const doc = ["---", "title: T", "---", "", "# Title", "", "Intro text.", "", "## Part", "", "| a | b |", "|---|---|", "| 1 | 2 |", "", "Tail."].join("\n");
const chunks = [
  { ordinal: 0, line_start: 5, line_end: 9, token_count: 10 },
  { ordinal: 1, line_start: 9, line_end: 15, token_count: 20 },
];

function renderDoc(highlight: [number, number] | null, show = true) {
  const { container } = render(
    <ReactMarkdown remarkPlugins={[remarkGfm]} rehypePlugins={[[rehypeChunkOverlay, { chunks, show, highlight }]] as never}>
      {blankFrontMatter(doc)}
    </ReactMarkdown>,
  );
  return container;
}

describe("chunk overlay", () => {
  it("keeps file line numbers, marks chunk starts, bands and overlaps", () => {
    const c = renderDoc(null);
    const blocks = [...c.querySelectorAll<HTMLElement>("[data-line]")].map((e) => [e.tagName, e.dataset.line, e.dataset.end]);
    expect(blocks).toEqual([["H1", "5", "5"], ["P", "7", "7"], ["H2", "9", "9"], ["TABLE", "11", "13"], ["P", "15", "15"]]);
    expect([...c.querySelectorAll(".chunk-marker")].map((m) => m.textContent)).toEqual([
      "chunk 0 · lines 5–9 · 10 tokens",
      "chunk 1 · lines 9–15 · 20 tokens",
    ]);
    expect(c.querySelector("h2")?.classList.contains("overlap")).toBe(true); // line 9 is in both chunks
    expect(c.querySelector("table")?.classList.contains("c1")).toBe(true);
  });

  it("highlights the blocks a line range touches, and hides the overlay when off", () => {
    const c = renderDoc([11, 12], false);
    expect([...c.querySelectorAll(".hl")].map((e) => e.tagName)).toEqual(["TABLE"]);
    expect(c.querySelectorAll(".chunk-marker").length).toBe(0);
  });

  it("parses ?lines", () => {
    expect(parseLines("11-26")).toEqual([11, 26]);
    expect(parseLines("30-4")).toEqual([4, 30]);
    expect(parseLines("7")).toEqual([7, 7]);
    expect(parseLines("x")).toBeNull();
  });
});
