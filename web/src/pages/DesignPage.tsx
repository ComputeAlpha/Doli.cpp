import { useState } from "react";

const TOKENS: [string, string, string][] = [
  ["--bg", "#000000", "Background (true black)"],
  ["--surface", "#0A0A0A", "Surface"],
  ["--surface-raised", "#111111", "Surface, raised"],
  ["--hairline", "#1C1C1C", "Hairline borders"],
  ["--accent", "#00E5FF", "Cyan: interactive, focus, RTX 3080 Ti"],
  ["--accent-2", "#00FF9C", "Green: success, healthy, Titan V"],
  ["--text", "#EDEDED", "Text, primary"],
  ["--text-2", "#8A8A8A", "Text, secondary"],
  ["--danger", "#FF4D5E", "Danger"],
];

/** The theme tokens and base components, for reviewing the visual system. */
export function DesignPage() {
  const [busy, setBusy] = useState(true);
  return (
    <section className="page">
      <div className="page-head"><h1>Design system</h1><span className="muted">spec 9.2</span></div>

      <h3>Colour tokens</h3>
      <div className="swatches">
        {TOKENS.map(([v, hex, label]) => (
          <div key={v} className="swatch panel">
            <div className="swatch-chip" style={{ background: `var(${v})` }} />
            <div className="mono" style={{ fontSize: 12 }}>{hex}</div>
            <div className="muted" style={{ fontSize: 12 }}>{label}</div>
          </div>
        ))}
      </div>

      <h3 style={{ marginTop: 32 }}>Controls</h3>
      <div className="row">
        <button className="btn primary">Primary</button>
        <button className="btn">Secondary</button>
        <button className="btn danger">Delete</button>
        <button className="btn" disabled>Disabled</button>
        <input className="input" placeholder="Input" aria-label="Example input" />
      </div>

      <h3 style={{ marginTop: 32 }}>State</h3>
      <div className="row">
        <span className="status-label"><span className="dot ok" /> ready</span>
        <span className="status-label"><span className="dot warn" /> starting</span>
        <span className="status-label"><span className="dot bad" /> failed</span>
        <span className="status-label"><span className="dot" /> stopped</span>
      </div>

      <h3 style={{ marginTop: 32 }}>RGB motion: processing states only</h3>
      <p className="muted" style={{ maxWidth: 640 }}>
        The spectrum appears only while something is processing: the composer border during generation, skeleton loaders,
        the queue indicator and the ingest progress bar. With <span className="mono">prefers-reduced-motion</span> it becomes a
        steady cyan.
      </p>
      <div className="grid cols-2">
        <div className={`panel card composer-demo${busy ? " spectrum-border" : ""}`}>
          <div className="muted">Composer, {busy ? "generating" : "idle"}</div>
          <button className="btn" style={{ marginTop: 12 }} onClick={() => setBusy((b) => !b)}>{busy ? "Stop" : "Generate"}</button>
        </div>
        <div className="panel card">
          <div className="muted" style={{ marginBottom: 8 }}>Ingest progress / queue</div>
          <div className="spectrum-bar" role="progressbar" aria-label="Example progress" />
          <div className="muted" style={{ margin: "16px 0 8px" }}>Skeleton</div>
          <div className="skeleton" style={{ height: 12, width: "80%" }} />
          <div className="skeleton" style={{ height: 12, width: "55%", marginTop: 8 }} />
        </div>
      </div>

      <h3 style={{ marginTop: 32 }}>Type</h3>
      <div className="panel card">
        <div>Sans: the interface text.</div>
        <div className="mono" style={{ marginTop: 8 }}>Mono 0123456789 · 61.4 tok/s · tokens, metrics and code</div>
      </div>
    </section>
  );
}
