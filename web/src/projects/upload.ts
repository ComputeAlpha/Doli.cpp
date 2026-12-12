// Folder and file uploads to POST /api/projects/{id}/documents.
// The server rejects the whole request if any file is not Markdown, larger
// than 4 MiB, or the request has more than 500 files or 64 MiB of body
// (frontend.md §4), so the app filters and batches first.

import { api, ApiError, type Schemas } from "../api/client";

export const DOC_EXT = /\.(md|mdx|markdown)$/i;
export const MAX_FILE_BYTES = 4 << 20;
export const MAX_BATCH_FILES = 500;
export const MAX_BATCH_BYTES = 48 << 20; // under the server's 64 MiB body limit, with room for multipart overhead

export interface PickedFile {
  file: File;
  /** Relative path inside the dropped or chosen folder (or the file name). */
  path: string;
}

export interface Plan {
  accepted: PickedFile[];
  skipped: { path: string; reason: string }[];
  batches: PickedFile[][];
}

const IGNORED_DIRS = /(^|\/)(\.git|node_modules|\.obsidian|\.vscode)(\/|$)/;

export function planUpload(files: PickedFile[]): Plan {
  const accepted: PickedFile[] = [];
  const skipped: Plan["skipped"] = [];
  const seen = new Set<string>();
  for (const f of files) {
    if (IGNORED_DIRS.test(f.path) || f.path.split("/").some((x) => x.startsWith(".") && x.length > 1)) continue;
    if (!DOC_EXT.test(f.path)) skipped.push({ path: f.path, reason: "not Markdown" });
    else if (f.file.size > MAX_FILE_BYTES) skipped.push({ path: f.path, reason: "larger than 4 MiB" });
    else if (seen.has(f.path)) skipped.push({ path: f.path, reason: "duplicate path" });
    else {
      seen.add(f.path);
      accepted.push(f);
    }
  }
  accepted.sort((a, b) => a.path.localeCompare(b.path));
  const batches: PickedFile[][] = [];
  let cur: PickedFile[] = [];
  let bytes = 0;
  for (const f of accepted) {
    if (cur.length && (cur.length >= MAX_BATCH_FILES || bytes + f.file.size > MAX_BATCH_BYTES)) {
      batches.push(cur);
      cur = [];
      bytes = 0;
    }
    cur.push(f);
    bytes += f.file.size;
  }
  if (cur.length) batches.push(cur);
  return { accepted, skipped, batches };
}

export interface UploadResult {
  id: number;
  path: string;
  status: Schemas["DocumentStatus"];
  change: "created" | "updated" | "unchanged";
}

export async function uploadBatch(projectId: number, batch: PickedFile[], prefix: string): Promise<UploadResult[]> {
  const form = new FormData();
  form.set("paths", JSON.stringify(batch.map((f) => f.path)));
  if (prefix.trim()) form.set("prefix", prefix.trim().replace(/^\/+|\/+$/g, ""));
  for (const f of batch) form.append("files", f.file, f.file.name);
  const r = await api("post", "/api/projects/{id}/documents", { path: { id: projectId }, form });
  return r.documents;
}

/** Files of a drop, walking folders (with their relative paths). */
export async function filesFromDrop(dt: DataTransfer): Promise<PickedFile[]> {
  const entries = [...dt.items].map((i) => i.webkitGetAsEntry?.()).filter((e): e is FileSystemEntry => !!e);
  if (!entries.length) return [...dt.files].map((file) => ({ file, path: file.name }));
  const out: PickedFile[] = [];
  async function walk(entry: FileSystemEntry, dir: string): Promise<void> {
    if (entry.isFile) {
      const file = await new Promise<File>((ok, fail) => (entry as FileSystemFileEntry).file(ok, fail));
      out.push({ file, path: dir + entry.name });
    } else if (entry.isDirectory) {
      const reader = (entry as FileSystemDirectoryEntry).createReader();
      // readEntries returns results in pages.
      for (;;) {
        const page = await new Promise<FileSystemEntry[]>((ok, fail) => reader.readEntries(ok, fail));
        if (!page.length) break;
        for (const e of page) await walk(e, `${dir}${entry.name}/`);
      }
    }
  }
  for (const e of entries) await walk(e, "");
  return out;
}

/** Files of an <input type=file> (webkitRelativePath when a folder was chosen). */
export function filesFromInput(list: FileList): PickedFile[] {
  return [...list].map((file) => ({ file, path: file.webkitRelativePath || file.name }));
}

export function uploadError(e: unknown): string {
  if (e instanceof ApiError) return e.status === 413 ? "The upload was larger than the server accepts (64 MiB per request)." : e.message;
  return String(e);
}
