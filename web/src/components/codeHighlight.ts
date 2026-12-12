// Syntax colors for fenced code (rehype plugin), on lowlight/highlight.js.
//
// - A fence with a language ("```cpp") is highlighted in it; common aliases
//   are mapped (sh and console to bash, c++ and hpp to cpp, jsonl to json).
// - A fence without one is detected among the languages below and colored
//   only when highlight.js is confident (relevance >= MIN_RELEVANCE).
//   Untagged blocks in the docs are mostly trees, diagrams and output, and
//   short snippets are ambiguous: plain is better than wrongly colored.
// - With detect off (an answer still streaming) untagged blocks stay plain;
//   detection costs up to ~13 ms per block, and would run on every token.
//
// The language goes on the <code> as data-language (and data-detected when
// guessed), for the code block's header (CodeBlock.tsx).

import type { Element, ElementContent, Root } from "hast";
import bash from "highlight.js/lib/languages/bash";
import c from "highlight.js/lib/languages/c";
import cmake from "highlight.js/lib/languages/cmake";
import cpp from "highlight.js/lib/languages/cpp";
import css from "highlight.js/lib/languages/css";
import diff from "highlight.js/lib/languages/diff";
import dockerfile from "highlight.js/lib/languages/dockerfile";
import go from "highlight.js/lib/languages/go";
import ini from "highlight.js/lib/languages/ini";
import java from "highlight.js/lib/languages/java";
import javascript from "highlight.js/lib/languages/javascript";
import json from "highlight.js/lib/languages/json";
import makefile from "highlight.js/lib/languages/makefile";
import markdown from "highlight.js/lib/languages/markdown";
import python from "highlight.js/lib/languages/python";
import rust from "highlight.js/lib/languages/rust";
import sql from "highlight.js/lib/languages/sql";
import typescript from "highlight.js/lib/languages/typescript";
import xml from "highlight.js/lib/languages/xml";
import yaml from "highlight.js/lib/languages/yaml";
import { createLowlight } from "lowlight";

const lowlight = createLowlight({
  bash, c, cmake, cpp, css, diff, dockerfile, go, ini, java, javascript, json, makefile, markdown, python, rust, sql, typescript, xml, yaml,
});
lowlight.registerAlias({
  bash: ["console", "shell", "shellsession", "terminal"],
  cpp: ["c++", "cuda", "cu"],
  json: ["jsonl", "json5", "jsonc"],
  dockerfile: ["containerfile"],
});

/** Detection candidates: C is left to cpp, which reads C as well and guesses C++ code better. */
const SUBSET = [
  "cpp", "python", "typescript", "javascript", "json", "bash", "sql", "yaml", "xml", "css", "rust", "go", "java", "diff", "ini", "makefile", "cmake", "dockerfile", "markdown",
];
export const MIN_RELEVANCE = 10;
const PLAIN = new Set(["text", "txt", "plain", "plaintext", "output", "log", "nohighlight", "no-highlight"]);

function textOf(node: Element | ElementContent): string {
  if (node.type === "text") return node.value;
  if (node.type === "element") return node.children.map(textOf).join("");
  return "";
}

function fenceLanguage(code: Element): string | null {
  const cls = code.properties.className;
  if (!Array.isArray(cls)) return null;
  const tag = cls.map(String).find((c) => c.startsWith("language-"));
  return tag ? tag.slice("language-".length).toLowerCase() : null;
}

export interface CodeHighlightOptions {
  /** Detect the language of untagged fences (off while an answer streams). */
  detect?: boolean;
}

export function rehypeCodeHighlight(opts: CodeHighlightOptions = {}) {
  const detect = opts.detect ?? true;
  const visit = (node: Root | Element) => {
    for (const child of node.children) {
      if (child.type !== "element") continue;
      if (child.tagName === "pre") {
        const code = child.children.find((n): n is Element => n.type === "element" && n.tagName === "code");
        if (code) highlight(code);
        continue;
      }
      visit(child);
    }
  };
  const highlight = (code: Element) => {
    const lang = fenceLanguage(code);
    const text = textOf(code);
    const cls = Array.isArray(code.properties.className) ? code.properties.className.map(String) : [];
    if (lang) {
      code.properties.dataLanguage = lang;
      if (PLAIN.has(lang) || !lowlight.registered(lang)) return;
      code.children = lowlight.highlight(lang, text).children as ElementContent[];
      code.properties.className = [...cls, "hljs"];
      return;
    }
    if (!detect || !text.trim()) return;
    const r = lowlight.highlightAuto(text, { subset: SUBSET });
    const found = r.data?.language;
    if (!found || (r.data?.relevance ?? 0) < MIN_RELEVANCE) return;
    code.children = r.children as ElementContent[];
    code.properties.className = [...cls, "hljs", `language-${found}`];
    code.properties.dataLanguage = found;
    code.properties.dataDetected = "true";
  };
  return (tree: Root) => visit(tree);
}

/** The code's text, for copying. */
export function codeText(node: Element | ElementContent): string {
  return textOf(node);
}
