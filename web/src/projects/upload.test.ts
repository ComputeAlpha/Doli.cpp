import { describe, expect, it } from "vitest";
import { MAX_BATCH_FILES, planUpload, type PickedFile } from "./upload";

const f = (path: string, size = 10): PickedFile => ({ path, file: { size, name: path.split("/").pop()! } as File });

describe("planUpload", () => {
  it("keeps Markdown, skips the rest with a reason, and ignores hidden and tool folders", () => {
    const p = planUpload([
      f("docs/a.md"), f("docs/b.MDX"), f("docs/c.markdown"), f("docs/img.png"), f("docs/notes.txt"),
      f("docs/big.md", 5 << 20), f(".git/HEAD.md"), f("docs/.obsidian/x.md"), f("node_modules/pkg/README.md"), f("docs/a.md"),
    ]);
    expect(p.accepted.map((x) => x.path)).toEqual(["docs/a.md", "docs/b.MDX", "docs/c.markdown"]);
    expect(p.skipped).toEqual([
      { path: "docs/img.png", reason: "not Markdown" },
      { path: "docs/notes.txt", reason: "not Markdown" },
      { path: "docs/big.md", reason: "larger than 4 MiB" },
      { path: "docs/a.md", reason: "duplicate path" },
    ]);
  });

  it("splits by file count and by bytes, under the server's limits", () => {
    const many = Array.from({ length: MAX_BATCH_FILES + 20 }, (_, i) => f(`n/${String(i).padStart(4, "0")}.md`));
    expect(planUpload(many).batches.map((b) => b.length)).toEqual([MAX_BATCH_FILES, 20]);
    const heavy = Array.from({ length: 30 }, (_, i) => f(`h/${i}.md`, 3 << 20)); // 90 MiB in all
    const batches = planUpload(heavy).batches;
    expect(batches.length).toBe(2);
    for (const b of batches) expect(b.reduce((n, x) => n + x.file.size, 0)).toBeLessThanOrEqual(48 << 20);
  });
});
