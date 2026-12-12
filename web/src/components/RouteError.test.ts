import { describe, expect, it, vi } from "vitest";
import { clearChunkReloadFlag, isChunkLoadError, reloadOnceForChunk } from "./RouteError";

class MemoryStorage {
  private m = new Map<string, string>();
  getItem(k: string) { return this.m.get(k) ?? null; }
  setItem(k: string, v: string) { this.m.set(k, v); }
  removeItem(k: string) { this.m.delete(k); }
}

describe("chunk load errors", () => {
  it("are told apart from other errors", () => {
    expect(isChunkLoadError(new TypeError("Failed to fetch dynamically imported module: http://x/assets/DashboardPage-1.js"))).toBe(true);
    expect(isChunkLoadError(new TypeError("Importing a module script failed."))).toBe(true);
    expect(isChunkLoadError(new Error("Cannot read properties of undefined"))).toBe(false);
  });

  it("reload the page once, not in a loop", () => {
    const storage = new MemoryStorage() as unknown as Storage;
    const reload = vi.fn();
    expect(reloadOnceForChunk(storage, reload)).toBe(true);
    expect(reloadOnceForChunk(storage, reload)).toBe(false);
    expect(reload).toHaveBeenCalledTimes(1);
    clearChunkReloadFlag(storage);
    expect(reloadOnceForChunk(storage, reload)).toBe(true);
  });
});
