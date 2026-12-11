import type { Schemas } from "../api/client";

export function StatusBadge({ status, error }: { status: Schemas["DocumentStatus"]; error?: string | null | undefined }) {
  return (
    <span className={`status-badge ${status}`} title={error ?? undefined}>
      {status === "indexing" ? <span className="spectrum-bar badge-sweep" aria-hidden /> : null}
      {status}
    </span>
  );
}
