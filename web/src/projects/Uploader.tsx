import { useQueryClient } from "@tanstack/react-query";
import { useRef, useState, type DragEvent } from "react";
import { keys } from "../api/queries";
import { fmtInt } from "../format";
import { projectKeys } from "./queries";
import { filesFromDrop, filesFromInput, planUpload, uploadBatch, uploadError, type PickedFile, type Plan, type UploadResult } from "./upload";

interface Progress {
  batch: number;
  batches: number;
  done: UploadResult[];
  skipped: Plan["skipped"];
  error?: string;
  finished: boolean;
}

/** Drag and drop (folders too) or pick files/folders of .md/.mdx, uploaded in batches. */
export function Uploader({ projectId }: { projectId: number }) {
  const qc = useQueryClient();
  const [over, setOver] = useState(false);
  const [prefix, setPrefix] = useState("");
  const [progress, setProgress] = useState<Progress | null>(null);
  const files = useRef<HTMLInputElement>(null);
  const folder = useRef<HTMLInputElement>(null);
  const busy = progress !== null && !progress.finished;

  async function run(picked: PickedFile[]) {
    if (busy) return;
    const plan = planUpload(picked);
    const p: Progress = { batch: 0, batches: plan.batches.length, done: [], skipped: plan.skipped, finished: false };
    setProgress({ ...p });
    for (const [i, batch] of plan.batches.entries()) {
      p.batch = i + 1;
      setProgress({ ...p });
      try {
        p.done = [...p.done, ...(await uploadBatch(projectId, batch, prefix))];
      } catch (e) {
        p.error = `Batch ${i + 1} of ${plan.batches.length}: ${uploadError(e)}`;
        break;
      }
      void qc.invalidateQueries({ queryKey: projectKeys.documents(projectId) });
    }
    p.finished = true;
    setProgress({ ...p });
    void qc.invalidateQueries({ queryKey: projectKeys.documents(projectId) });
    void qc.invalidateQueries({ queryKey: keys.projects });
    void qc.invalidateQueries({ queryKey: projectKeys.project(projectId) });
  }

  async function onDrop(e: DragEvent) {
    e.preventDefault();
    setOver(false);
    await run(await filesFromDrop(e.dataTransfer));
  }

  const count = (c: UploadResult["change"]) => progress?.done.filter((d) => d.change === c).length ?? 0;

  return (
    <div className="uploader">
      <div
        className={`dropzone panel${over ? " over" : ""}${busy ? " spectrum-border" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => void onDrop(e)}
        aria-label="Drop Markdown files or folders here"
      >
        <div>Drop a folder or <span className="mono">.md</span> / <span className="mono">.mdx</span> files here</div>
        <div className="row" style={{ justifyContent: "center" }}>
          <button className="btn" onClick={() => folder.current?.click()} disabled={busy}>Choose folder</button>
          <button className="btn" onClick={() => files.current?.click()} disabled={busy}>Choose files</button>
          <label className="ctl">
            <span className="muted small">Into folder</span>
            <input className="input" placeholder="(top level)" value={prefix} onChange={(e) => setPrefix(e.target.value)} aria-label="Upload into folder" />
          </label>
        </div>
        <div className="muted small">Other files are skipped. Documents with unchanged content are not indexed again.</div>
        <input ref={files} type="file" multiple accept=".md,.mdx,.markdown" hidden aria-label="Choose files" onChange={(e) => { if (e.target.files) void run(filesFromInput(e.target.files)); e.target.value = ""; }} />
        <input ref={folder} type="file" hidden aria-label="Choose folder" {...{ webkitdirectory: "", directory: "" }} onChange={(e) => { if (e.target.files) void run(filesFromInput(e.target.files)); e.target.value = ""; }} />
      </div>
      {progress ? (
        <div className="upload-result small" role="status">
          {!progress.finished ? (
            <span>Uploading batch {progress.batch} of {progress.batches}…</span>
          ) : (
            <span>
              Uploaded {fmtInt(progress.done.length)}: {count("created")} new, {count("updated")} changed, {count("unchanged")} unchanged.
            </span>
          )}
          {progress.skipped.length ? (
            <details>
              <summary className="muted">{progress.skipped.length} skipped</summary>
              <ul className="list mono">{progress.skipped.slice(0, 200).map((s) => <li key={s.path}>{s.path}: {s.reason}</li>)}</ul>
            </details>
          ) : null}
          {progress.error ? <div className="danger">{progress.error}</div> : null}
          {progress.finished ? <button className="btn ghost" onClick={() => setProgress(null)}>Dismiss</button> : null}
        </div>
      ) : null}
    </div>
  );
}
