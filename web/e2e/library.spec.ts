import { expect, test } from "@playwright/test";
import { findIndexedDocument, REAL } from "./env";

const md = (s: string) => Buffer.from(s);

test("create a project, upload documents, watch indexing, open one, delete the project", async ({ page }) => {
  await page.goto("/projects");
  await page.getByRole("button", { name: "New project" }).click();
  const name = `Manuals ${Date.now()}`;
  await page.getByLabel("Project name").fill(name);
  await page.getByLabel("Project description").fill("Bike manuals");
  await page.getByRole("button", { name: "Create" }).click();
  await expect(page.getByRole("heading", { level: 1, name })).toBeVisible();

  await page.getByLabel("Upload into folder").fill("manuals");
  await page.getByLabel("Choose files").setInputFiles([
    { name: "brakes.md", mimeType: "text/markdown", buffer: md("---\ntitle: Brakes\n---\n# Brakes\n\nPads wear.\n\n## Disc\n\nBleed yearly.\n") },
    { name: "gears.mdx", mimeType: "text/markdown", buffer: md("# Gears\n\nIndex them.\n") },
    { name: "photo.png", mimeType: "image/png", buffer: md("x") },
  ]);
  const status = page.getByRole("status").filter({ hasText: "Uploaded" });
  await expect(status).toContainText("Uploaded 2: 2 new");
  await expect(status).toContainText("1 skipped");
  // Indexing runs in the background; the list polls until both are ready.
  await expect(page.getByLabel("Indexing progress")).toContainText("2 ready", { timeout: 15_000 });

  await page.getByRole("link", { name: "manuals/brakes.md" }).click();
  await expect(page.locator(".viewer-head h1")).toHaveText("Brakes");
  await expect(page.locator(".chunk-marker").first()).toBeVisible();
  await page.getByRole("tab", { name: /Chunks/ }).click();
  await expect(page.locator(".chunk-row")).toHaveCount(2);

  // Rename, then delete the project.
  await page.goto("/projects");
  await page.getByRole("link", { name: new RegExp(name) }).click();
  await page.getByRole("tab", { name: "Settings" }).click();
  await page.getByLabel("Project name").fill(`${name} (renamed)`);
  await page.getByRole("button", { name: "Save" }).click();
  await expect(page.getByRole("heading", { level: 1, name: `${name} (renamed)` })).toBeVisible();
  page.once("dialog", (d) => void d.accept());
  await page.getByRole("button", { name: "Delete project" }).click();
  await expect(page).toHaveURL(/\/projects$/);
  await expect(page.getByText(`${name} (renamed)`)).toHaveCount(0);
});

test("import a CSV table and preview it", async ({ page }) => {
  const { projectId } = await findIndexedDocument(page.request);
  await page.goto(`/projects/${projectId}?tab=tables`);
  const table = `rentals_${Date.now()}`;
  await page.getByLabel("Choose CSV files").setInputFiles({ name: `${table}.csv`, mimeType: "text/csv", buffer: md("Bike,Price\nCity,12\nCargo,30\n") });
  await page.getByRole("button", { name: table }).click();
  await expect(page.locator(".table-preview")).toContainText("Cargo");
  // A second import with the same name conflicts until "Replace existing" is ticked.
  await page.getByLabel("Choose CSV files").setInputFiles({ name: `${table}.csv`, mimeType: "text/csv", buffer: md("Bike,Price\nKids,8\n") });
  await expect(page.locator(".toast.error")).toContainText("Replace existing");
});

test("a citation link opens the document at its lines; source view and chunks", async ({ page }) => {
  const { doc } = await findIndexedDocument(page.request);
  const c = doc.chunks[1]!;
  await page.goto(`/library/${doc.id}?lines=${c.line_start}-${c.line_end}`);
  await expect(page.locator(".viewer-head h1")).toHaveText(doc.title);
  await expect(page.locator(".doc-md .hl").first()).toBeVisible();
  await page.getByRole("tab", { name: "Source" }).click();
  await expect(page.locator(".src-line.hit")).toHaveCount(c.line_end - c.line_start + 1);
  const last = doc.chunks.at(-1)!;
  await page.getByRole("tab", { name: /Chunks/ }).click();
  await page.locator(".chunk-row").nth(doc.chunks.length - 1).click();
  await expect(page.locator(".src-line.hit").first()).toHaveAttribute("data-line", String(last.line_start));
  if (doc.outline.length) {
    await page.getByRole("tab", { name: "Outline" }).click();
    await expect(page.getByRole("navigation", { name: "Outline" })).toContainText(doc.outline.at(-1)!.title);
  }
});

test("the retrieval debugger shows each step side by side", async ({ page }) => {
  const { projectId } = await findIndexedDocument(page.request);
  await page.goto(`/library?project=${projectId}`);
  await page.getByLabel("Query").fill("How much is a full service?");
  await page.getByRole("button", { name: "Search" }).click();
  for (const col of ["Dense", "Sparse", "Fused", "Reranked"]) await expect(page.getByRole("heading", { name: col })).toBeVisible();
  await expect(page.getByLabel("Retrieval timings")).toContainText("rerank");
  await page.locator(".rank-row.kept").first().click();
  await expect(page.getByLabel("Citation source")).toBeVisible();
  if (!REAL) await expect(page.getByLabel("Citation source")).toContainText("service-menu.md");

  await page.getByLabel("Rerank").uncheck();
  await page.getByRole("button", { name: "Search" }).click();
  await expect(page.getByText("reranker off")).toBeVisible();
});
