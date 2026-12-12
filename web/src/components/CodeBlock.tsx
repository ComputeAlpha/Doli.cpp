import type { Element } from "hast";
import { useState, type ComponentProps, type ReactNode } from "react";
import { codeText } from "./codeHighlight";
import { toast } from "./toasts";
import "./code.css";

type PreProps = ComponentProps<"pre"> & { node?: Element | undefined; children?: ReactNode };

/**
 * A fenced code block (react-markdown's `pre`): a header with the language,
 * whether it was detected, and Copy; the colors come from codeHighlight.ts.
 * The block's own attributes (the document viewer's data-line, chunk band
 * classes) stay on the outer element.
 */
export function CodeBlock({ node, children, className, ...rest }: PreProps) {
  const code = node?.children.find((n): n is Element => n.type === "element" && n.tagName === "code");
  const lang = code?.properties.dataLanguage ? String(code.properties.dataLanguage) : null;
  const detected = code?.properties.dataDetected === "true";
  const [copied, setCopied] = useState(false);

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(code ? codeText(code).replace(/\n$/, "") : "");
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch {
      toast("Could not copy: the browser refused clipboard access", "error");
    }
  };

  return (
    <div className={["code-block", className].filter(Boolean).join(" ")} {...(rest as ComponentProps<"div">)}>
      <div className="code-head">
        <span className="code-lang mono" title={detected ? "Language detected from the code" : undefined}>
          {lang ?? "text"}
          {detected ? <span className="code-detected"> · detected</span> : null}
        </span>
        <button type="button" className="code-copy" onClick={copy} aria-label="Copy code">
          {copied ? "Copied" : "Copy"}
        </button>
      </div>
      <pre>{children}</pre>
    </div>
  );
}
