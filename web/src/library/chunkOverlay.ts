// A rehype plugin that maps rendered Markdown back to source lines: each
// top-level block gets data-line/data-end, the chunk band it belongs to,
// a marker where a chunk starts, and a highlight class for a line range.
// (Positions come from the Markdown parser; front matter is blanked out
// beforehand so line numbers stay those of the file.)

import type { Element, ElementContent, Root } from "hast";

export interface ChunkSpan {
  ordinal: number;
  line_start: number;
  line_end: number;
  token_count: number;
}

export interface OverlayOptions {
  chunks: ChunkSpan[];
  show: boolean;
  highlight: [number, number] | null;
}

function marker(c: ChunkSpan): Element {
  return {
    type: "element",
    tagName: "div",
    properties: { className: ["chunk-marker", `c${c.ordinal % 4}`], dataChunk: String(c.ordinal), ariaHidden: "true" },
    children: [{ type: "text", value: `chunk ${c.ordinal} · lines ${c.line_start}–${c.line_end} · ${c.token_count} tokens` }],
  };
}

export function rehypeChunkOverlay(opts: OverlayOptions) {
  return (tree: Root) => {
    const out: Root["children"] = [];
    const started = new Set<number>();
    for (const node of tree.children) {
      if (node.type !== "element" || !node.position) {
        out.push(node);
        continue;
      }
      const from = node.position.start.line;
      const to = node.position.end.line;
      const cls = [...((node.properties.className as string[] | undefined) ?? []), "blk"];
      node.properties.dataLine = String(from);
      node.properties.dataEnd = String(to);
      if (opts.show && opts.chunks.length) {
        const covering = opts.chunks.filter((c) => c.line_start <= to && c.line_end >= from);
        for (const c of opts.chunks)
          if (!started.has(c.ordinal) && c.line_start <= to) {
            started.add(c.ordinal);
            out.push(marker(c) as ElementContent as Root["children"][number]);
          }
        if (covering.length) {
          cls.push("chunk-band", `c${covering[0]!.ordinal % 4}`);
          if (covering.length > 1) cls.push("overlap");
        } else cls.push("unchunked");
      }
      if (opts.highlight && from <= opts.highlight[1] && to >= opts.highlight[0]) cls.push("hl");
      node.properties.className = cls;
      out.push(node);
    }
    tree.children = out;
  };
}

/** Replaces YAML front matter with blank lines, keeping every later line number. */
export function blankFrontMatter(content: string): string {
  const lines = content.split("\n");
  if (lines[0] !== "---") return content;
  const end = lines.indexOf("---", 1);
  if (end < 0) return content;
  for (let i = 0; i <= end; i++) lines[i] = "";
  return lines.join("\n");
}

export function parseLines(v: string | null): [number, number] | null {
  const m = v ? /^(\d+)(?:-(\d+))?$/.exec(v) : null;
  if (!m) return null;
  const a = Number(m[1]);
  const b = m[2] ? Number(m[2]) : a;
  return [Math.min(a, b), Math.max(a, b)];
}
