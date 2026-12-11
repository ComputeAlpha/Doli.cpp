import { Placeholder } from "./Placeholder";

export const ChatPage = () => (
  <Placeholder title="Chat" milestone="M3.1"
    items={["Chat list (ad hoc and per project)", "Streamed messages with collapsible reasoning", "Tool-call cards", "Citation chips → source chunk", "Image attach", "Context mode, effort and web-search controls", "Live TPS, context meter and queue state", "Cancel"]}
    endpoints={["GET/POST /api/chats", "PATCH/DELETE /api/chats/{id}", "GET /api/chats/{id}/messages", "POST /api/chats/{id}/messages → SSE", "POST /api/generation/cancel", "GET /api/queue", "GET /api/live → SSE"]} />
);
export const ProjectsPage = () => (
  <Placeholder title="Projects" milestone="M3.2"
    items={["Project list and CRUD", "Drag-and-drop folder upload (.md/.mdx)", "Ingest status and progress", "Re-index", "CSV tables", "Chunk browser"]}
    endpoints={["GET/POST /api/projects", "GET/PATCH/DELETE /api/projects/{id}", "GET/POST /api/projects/{id}/documents", "POST /api/documents/{id}/reindex", "GET/POST /api/projects/{id}/tables"]} />
);
export const LibraryPage = () => (
  <Placeholder title="Library" milestone="M3.2"
    items={["Rendered Markdown viewer", "Heading outline", "Chunk boundary overlay", "Retrieval debugger: dense, sparse, fused and reranked side by side"]}
    endpoints={["GET /api/documents/{id}?content=true", "POST /api/projects/{id}/search"]} />
);
export const DashboardPage = () => (
  <Placeholder title="Dashboard" milestone="M3.4"
    items={["Routing grid (48 × 128)", "Expert graph", "Loop view", "Token timeline", "Throughput", "Memory"]}
    endpoints={["GET /api/live → SSE", "GET /api/runs/{id}/frames (binary)", "GET /api/analytics/{experts,coactivation,loop,throughput}"]} />
);
export const RunsPage = () => (
  <Placeholder title="Runs" milestone="M3.3"
    items={["Run list with filters", "Run detail with token timeline", "Per-token routing", "Replay launcher and results"]}
    endpoints={["GET /api/runs", "GET /api/runs/{id}", "GET /api/runs/{id}/frames", "POST /api/runs/{id}/replay"]} />
);
export const SystemPage = () => (
  <Placeholder title="System" milestone="M3.3"
    items={["Placement plan per tier", "Device memory bars and temperatures", "Engine state and restart", "Context-mode switch", "Build info"]}
    endpoints={["GET /api/system", "POST /api/system/engine/restart", "POST /api/system/context-mode", "GET /api/live → SSE"]} />
);
export const SettingsPage = () => (
  <Placeholder title="Settings" milestone="M3.3"
    items={["Sampler defaults", "Telemetry rate", "Web search key", "Prompt versions with diff and activate", "Evaluation results"]}
    endpoints={["GET/PUT /api/settings", "GET/POST /api/prompts", "POST /api/prompts/{id}/activate", "GET /api/evals", "POST /api/evals/runs"]} />
);
export const NotFoundPage = () => (
  <section className="page"><h1>Not found</h1><p className="muted">No screen at this address.</p></section>
);
