import type { APIRequestContext } from "@playwright/test";

/** True when the flows run against a real doli-server (npm run e2e:server), not mock mode. */
export const REAL = process.env.DOLI_E2E_REAL === "1";

/** The first project with a ready document that has at least two chunks, found through the API. */
export async function findIndexedDocument(request: APIRequestContext) {
  const { projects } = (await (await request.get("/api/projects")).json()) as { projects: { id: number }[] };
  for (const p of projects) {
    const { documents } = (await (await request.get(`/api/projects/${p.id}/documents`)).json()) as { documents: { id: number; status: string; chunk_count: number }[] };
    for (const d of documents.filter((x) => x.status === "ready" && x.chunk_count >= 2)) {
      const detail = (await (await request.get(`/api/documents/${d.id}`)).json()) as {
        id: number; title: string; chunks: { ordinal: number; line_start: number; line_end: number }[]; outline: { title: string }[];
      };
      return { projectId: p.id, doc: detail };
    }
  }
  throw new Error("no project has an indexed document with two or more chunks");
}
