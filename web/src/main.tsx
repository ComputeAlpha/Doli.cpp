import { QueryClientProvider } from "@tanstack/react-query";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { clearChunkReloadFlag, reloadOnceForChunk } from "./components/RouteError";
import { queryClient } from "./api/queries";
import "./theme/global.css";
import "./theme/common.css";
import "./components/shell.css";

// A lazy screen whose file is gone (a new build on the server): reload once.
window.addEventListener("vite:preloadError", (e) => {
  if (reloadOnceForChunk()) e.preventDefault();
});
// This page loaded, so a later chunk failure may reload again.
window.addEventListener("load", () => setTimeout(clearChunkReloadFlag, 10_000));

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <App />
    </QueryClientProvider>
  </StrictMode>,
);
