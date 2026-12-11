import { useQuery } from "@tanstack/react-query";
import { api } from "../api/client";
import { keys } from "../api/queries";

export const projectKeys = {
  project: (id: number) => ["project", id] as const,
  documents: (id: number) => ["project", id, "documents"] as const,
  tables: (id: number) => ["project", id, "tables"] as const,
  table: (id: number, name: string) => ["project", id, "tables", name] as const,
  document: (id: number) => ["document", id] as const,
  documentContent: (id: number) => ["document", id, "content"] as const,
};

export function useProjects() {
  return useQuery({ queryKey: keys.projects, queryFn: ({ signal }) => api("get", "/api/projects", { signal }) });
}

export function useProject(id: number) {
  return useQuery({ queryKey: projectKeys.project(id), queryFn: ({ signal }) => api("get", "/api/projects/{id}", { path: { id }, signal }) });
}

/** Polls every second while anything is pending or indexing (frontend.md §4), then stops. */
export function useDocuments(projectId: number | null) {
  return useQuery({
    queryKey: projectKeys.documents(projectId ?? 0),
    queryFn: ({ signal }) => api("get", "/api/projects/{id}/documents", { path: { id: projectId! }, signal }),
    enabled: projectId !== null,
    refetchInterval: (q) => {
      const c = q.state.data?.counts;
      return c && c.pending + c.indexing > 0 ? 1000 : false;
    },
  });
}
