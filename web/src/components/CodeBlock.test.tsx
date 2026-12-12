import { fireEvent, render, waitFor } from "@testing-library/react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { describe, expect, it, vi } from "vitest";
import { Markdown } from "../chat/Markdown";
import { rehypeChunkOverlay } from "../library/chunkOverlay";
import { CodeBlock } from "./CodeBlock";
import { rehypeCodeHighlight } from "./codeHighlight";

const fence = (lang: string, body: string) => "```" + lang + "\n" + body + "\n```\n";

const CPP = [
  "#include <vector>",
  "#include <string>",
  "",
  "namespace doli {",
  "template <typename T>",
  "class Ring {",
  " public:",
  "  explicit Ring(std::size_t n) : buf_(n) {}",
  "  void push(const T& v) { buf_[head_++ % buf_.size()] = v; }",
  "  std::size_t size() const noexcept { return buf_.size(); }",
  " private:",
  "  std::vector<T> buf_;",
  "  std::size_t head_ = 0;",
  "};",
  "}  // namespace doli",
].join("\n");

function md(text: string, streaming = false) {
  return render(<Markdown text={text} citations={false} streaming={streaming} />).container;
}

describe("code blocks", () => {
  it("colors a tagged fence and labels it", () => {
    const c = md(fence("python", "def f(x):\n    return x * 2  # double"));
    expect(c.querySelector(".code-lang")?.textContent).toBe("python");
    expect(c.querySelector("code.hljs .hljs-keyword")?.textContent).toBe("def");
    expect(c.querySelector(".hljs-comment")?.textContent).toBe("# double");
  });

  it("maps aliases and keeps unknown or plain languages as text", () => {
    expect(md(fence("console", "echo $HOME")).querySelector(".hljs-built_in, .hljs-variable")).not.toBeNull();
    expect(md(fence("jsonl", '{"a": 1}')).querySelector(".hljs-attr")?.textContent).toBe('"a"');
    const plain = md(fence("text", "def f(): pass"));
    expect(plain.querySelector(".code-lang")?.textContent).toBe("text");
    expect(plain.querySelector("[class^=hljs-]")).toBeNull();
    const unknown = md(fence("klingon", "qapla'"));
    expect(unknown.querySelector(".code-lang")?.textContent).toBe("klingon");
    expect(unknown.querySelector("code")?.textContent).toBe("qapla'\n");
  });

  it("detects an untagged fence when confident, and says so", () => {
    const c = md(fence("", CPP));
    expect(c.querySelector(".code-lang")?.textContent).toBe("cpp · detected");
    expect(c.querySelector(".hljs-keyword")).not.toBeNull();
    expect(c.querySelector("code")?.textContent).toBe(CPP + "\n");
  });

  it("leaves diagrams and short ambiguous text plain", () => {
    const c = md(fence("", "Browser (React/TS, WebGL)\n   │\n   ▼\ndoli-server ── engines"));
    expect(c.querySelector(".code-lang")?.textContent).toBe("text");
    expect(c.querySelector("[class^=hljs-]")).toBeNull();
  });

  it("does not detect while the answer streams, but still colors tagged fences", () => {
    const c = md(fence("", CPP) + fence("cpp", "int x = 1;"), true);
    const blocks = c.querySelectorAll(".code-block");
    expect(blocks[0]!.querySelector(".code-lang")?.textContent).toBe("text");
    expect(blocks[0]!.querySelector("[class^=hljs-]")).toBeNull();
    expect(blocks[1]!.querySelector(".hljs-type, .hljs-keyword")).not.toBeNull();
  });

  it("copies the code's text", async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.assign(navigator, { clipboard: { writeText } });
    const c = md(fence("bash", "cmake --preset release\ncmake --build build/release"));
    fireEvent.click(c.querySelector(".code-copy")!);
    expect(writeText).toHaveBeenCalledWith("cmake --preset release\ncmake --build build/release");
    await waitFor(() => expect(c.querySelector(".code-copy")?.textContent).toBe("Copied"));
  });

  it("keeps the document viewer's line numbers and chunk bands on the block", () => {
    const doc = "# T\n\n" + fence("cpp", "int x = 1;") + "\nTail.";
    const { container } = render(
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        rehypePlugins={[[rehypeCodeHighlight, { detect: true }], [rehypeChunkOverlay, { chunks: [{ ordinal: 0, line_start: 1, line_end: 7, token_count: 9 }], show: true, highlight: [3, 3] }]] as never}
        components={{ pre: CodeBlock }}
      >
        {doc}
      </ReactMarkdown>,
    );
    const block = container.querySelector<HTMLElement>(".code-block")!;
    expect([block.dataset.line, block.dataset.end]).toEqual(["3", "5"]);
    expect(block.classList.contains("chunk-band")).toBe(true);
    expect(block.classList.contains("hl")).toBe(true);
    expect(block.querySelector(".hljs-type, .hljs-keyword")).not.toBeNull();
  });
});
