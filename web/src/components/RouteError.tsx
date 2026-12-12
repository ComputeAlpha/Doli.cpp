import { useEffect } from "react";
import { isRouteErrorResponse, useRouteError } from "react-router-dom";

const RELOADED = "doli:reloaded-for-chunk";

/** A screen's code could not be fetched: usually an open tab after the server got a new build. */
export function isChunkLoadError(e: unknown): boolean {
  const m = e instanceof Error ? `${e.name}: ${e.message}` : String(e);
  return /Failed to fetch dynamically imported module|Importing a module script failed|error loading dynamically imported module|ChunkLoadError|Unable to preload CSS/i.test(m);
}

/**
 * Reloads the page once for a chunk that failed to load (the new build has
 * other file names). The flag in sessionStorage stops a reload loop when the
 * server really is missing the file; it is cleared once a page loads fine.
 */
export function reloadOnceForChunk(storage: Storage = sessionStorage, reload: () => void = () => location.reload()): boolean {
  if (storage.getItem(RELOADED)) return false;
  storage.setItem(RELOADED, "1");
  reload();
  return true;
}

export function clearChunkReloadFlag(storage: Storage = sessionStorage) {
  storage.removeItem(RELOADED);
}

/** The router's error element: a failed screen, without losing the rest of the app. */
export function RouteError() {
  const error = useRouteError();
  const chunk = isChunkLoadError(error);
  useEffect(() => {
    if (chunk) reloadOnceForChunk();
  }, [chunk]);
  const message = isRouteErrorResponse(error) ? `${error.status} ${error.statusText}` : error instanceof Error ? error.message : String(error);
  return (
    <section className="page" role="alert">
      <h1>{chunk ? "This screen needs a reload" : "This screen failed"}</h1>
      <p className="muted">
        {chunk
          ? "The app was updated on the server since this tab was opened, or the server could not be reached while loading the screen."
          : "Something went wrong while showing it. The rest of the app still works."}
      </p>
      <p>
        <button type="button" className="btn primary" onClick={() => location.reload()}>Reload</button>
      </p>
      {chunk ? null : <pre className="mono small muted" style={{ whiteSpace: "pre-wrap" }}>{message}</pre>}
    </section>
  );
}
