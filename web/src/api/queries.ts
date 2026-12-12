// TanStack Query keys and hooks shared across screens.

import { QueryClient, useQuery } from "@tanstack/react-query";
import { api, ApiError } from "./client";

export const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 2_000,
      refetchOnWindowFocus: false,
      // Never retry a client error; retry outages (network, 5xx) with backoff.
      retry: (count, err) => {
        if (err instanceof ApiError && err.status >= 400 && err.status < 500) return false;
        return count < 3;
      },
      retryDelay: (n) => Math.min(1000 * 2 ** n, 8000),
    },
  },
});

export const keys = {
  health: ["health"] as const,
  system: ["system"] as const,
  queue: ["queue"] as const,
  chats: (projectId?: number) => ["chats", projectId ?? "all"] as const,
  projects: ["projects"] as const,
};

/** Health always answers 200; `status` says ok or degraded (frontend.md §3). */
export function useHealth() {
  return useQuery({
    queryKey: keys.health,
    queryFn: ({ signal }) => api("get", "/api/health", { signal }),
    refetchInterval: 5_000,
    retry: false,
  });
}

export function useSystem(enabled = true) {
  return useQuery({
    queryKey: keys.system,
    queryFn: ({ signal }) => api("get", "/api/system", { signal }),
    refetchInterval: 2_000,
    enabled,
  });
}
