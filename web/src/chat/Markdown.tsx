import { createContext, memo, useContext } from "react";
import ReactMarkdown, { defaultUrlTransform, type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import type { Schemas } from "../api/client";

type Passage = Schemas["Passage"];

export interface CitationCtx {
  passages: Record<string, Passage>;
  open: (p: Passage) => void;
}
export const Citations = createContext<CitationCtx>({ passages: {}, open: () => {} });

const CITE = /\[(\d+:\d+)\]/g;

/** Turns `[3:12]` into links the renderer shows as chips; code is left alone. */
export function linkCitations(md: string): string {
  return md
    .split(/(```[\s\S]*?(?:```|$)|`[^`\n]*`)/g)
    .map((part, i) => (i % 2 === 1 ? part : part.replace(CITE, (_m, id: string) => `[${id}](cite:${id})`)))
    .join("");
}

function CitationChip({ id }: { id: string }) {
  const { passages, open } = useContext(Citations);
  const p = passages[id];
  if (!p) return <span className="cite-chip missing" title="This passage was not retrieved in this turn">{id}</span>;
  const where = p.heading_path.at(-1) ?? p.title;
  return (
    <button type="button" className="cite-chip" onClick={() => open(p)} title={`${p.path}, lines ${p.line_start}–${p.line_end}`}>
      <span className="cite-doc">{p.path.split("/").pop()}</span>
      <span className="cite-where">{where}</span>
    </button>
  );
}

const components: Components = {
  a({ href, children }) {
    if (href?.startsWith("cite:")) return <CitationChip id={href.slice(5)} />;
    return <a href={href} target="_blank" rel="noreferrer noopener">{children}</a>;
  },
  table({ children }) {
    return <div className="md-table"><table>{children}</table></div>;
  },
};

function urlTransform(url: string): string {
  return url.startsWith("cite:") ? url : defaultUrlTransform(url);
}

export const Markdown = memo(function Markdown({ text, citations = true }: { text: string; citations?: boolean }) {
  return (
    <div className="md">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={components} urlTransform={urlTransform}>
        {citations ? linkCitations(text) : text}
      </ReactMarkdown>
    </div>
  );
});
