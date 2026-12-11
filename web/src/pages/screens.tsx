import { Placeholder } from "./Placeholder";

export const DashboardPage = () => (
  <Placeholder title="Dashboard" milestone="M3.4"
    items={["Routing grid (48 × 128)", "Expert graph", "Loop view", "Token timeline", "Throughput", "Memory"]}
    endpoints={["GET /api/live → SSE", "GET /api/runs/{id}/frames (binary)", "GET /api/analytics/{experts,coactivation,loop,throughput}"]} />
);
export const NotFoundPage = () => (
  <section className="page"><h1>Not found</h1><p className="muted">No screen at this address.</p></section>
);
