import { useHealth } from "../api/queries";

/** Global banner for outages (frontend.md §3): server unreachable or degraded. */
export function Banner() {
  const { data, isError } = useHealth();
  if (isError) return <div className="banner bad" role="alert">The server cannot be reached. Retrying…</div>;
  if (data?.status === "degraded") {
    const parts: string[] = [];
    if (!data.database.ok) parts.push("database unavailable");
    for (const [role, e] of Object.entries(data.engines)) if (e && e.enabled && e.state !== "ready") parts.push(`${role} engine ${e.state}`);
    return <div className="banner warn" role="status">Degraded: {parts.join(", ") || "see System"}</div>;
  }
  return null;
}
