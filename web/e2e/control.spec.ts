import { expect, test } from "@playwright/test";
import { REAL } from "./env";

// These change server-wide state (mode, settings, prompts), so they run one after another.
test.describe.configure({ mode: "serial" });

test("system shows devices, engines and the plan, and switches the context mode", async ({ page }) => {
  await page.goto("/system");
  await expect(page.getByLabel("GPU 0", { exact: true })).toBeVisible();
  await expect(page.getByRole("meter", { name: "GPU 0 memory" })).toBeVisible();
  await expect(page.getByLabel("llm engine")).toContainText("ready");
  await expect(page.getByLabel("Placement plan")).toContainText("feasible");
  const { model } = (await (await page.request.get("/api/system")).json()) as { model?: { layout?: { layers?: number } } };
  await expect(page.getByLabel("Layer placement").locator(".layer")).toHaveCount(model?.layout?.layers ?? 24);
  test.skip(REAL, "a mode switch reloads the real engine");
  const modes = page.getByRole("group", { name: "Context mode" });
  await modes.getByRole("button", { name: "32k" }).click();
  await page.getByRole("button", { name: "Switch" }).click();
  await expect(page.locator(".toast")).toContainText("Context mode is now 32k");
  await expect(page.getByLabel("Placement plan")).toContainText("mode 32k");
  await modes.getByRole("button", { name: "64k" }).click();
  await page.getByRole("button", { name: "Switch" }).click();
  await expect(page.locator(".toast").last()).toContainText("Context mode is now 64k");
  await page.getByLabel("aux engine").getByRole("button", { name: "Restart" }).click();
  await expect(page.locator(".toast").last()).toContainText("Aux engine restarted");
});

test("settings: range check, save, reload, restore", async ({ page }) => {
  await page.goto("/settings");
  const t = page.getByLabel("Temperature");
  const before = await t.inputValue();
  await t.fill("9");
  await expect(page.getByText("must be in [0, 5]")).toBeVisible();
  await expect(page.getByRole("button", { name: "Save" })).toBeDisabled();
  await t.fill("0.7");
  await expect(page.getByText("1 unsaved change")).toBeVisible();
  await page.getByRole("button", { name: "Save" }).click();
  await expect(page.locator(".toast").last()).toContainText("Saved");
  await page.reload();
  await expect(page.getByLabel("Temperature")).toHaveValue("0.7");
  await page.getByLabel("Temperature").fill(before);
  await page.getByRole("button", { name: "Save" }).click();
  await expect(page.getByText("No changes")).toBeVisible();
  // Engine settings warn before they restart anything. The KV choices are the served
  // model's: Inkling has auto, f16, q8_0; Qwen4 only auto (each mode fixes its cache).
  const kv = page.getByLabel("KV precision");
  const current = await kv.inputValue();
  const other = (await kv.locator("option").allTextContents()).find((o) => o !== current);
  if (other) {
    await kv.selectOption(other);
    await expect(page.getByText("saving restarts the LLM engine")).toBeVisible();
    await page.getByRole("button", { name: "Discard" }).click();
  }
});

test("web search key is write-only", async ({ page }) => {
  test.skip(REAL, "would replace the real key");
  await page.goto("/settings?tab=web");
  await page.getByLabel("Web search API key").fill("secret");
  await page.getByRole("button", { name: /Save key|Replace key/ }).click();
  await expect(page.getByText("A key is set.")).toBeVisible();
  await expect(page.getByLabel("Web search API key")).toHaveValue("");
  page.once("dialog", (d) => void d.accept());
  await page.getByRole("button", { name: "Remove" }).click();
  await expect(page.getByText(/No key is set/)).toBeVisible();
});

test("prompt versions: diff, new version, activate", async ({ page }) => {
  test.skip(REAL, "would change the active prompt");
  await page.goto("/settings?tab=prompts");
  await expect(page.getByLabel("Difference")).toContainText("Prefer a small table");
  await page.getByRole("button", { name: "New version" }).click();
  const text = page.getByLabel("Prompt text");
  await text.fill(`${await text.inputValue()}\nUse British spelling.`);
  await expect(page.getByLabel("Difference").first()).toContainText("Use British spelling.");
  await page.getByLabel("Note").fill("spelling");
  await page.getByRole("button", { name: "Save version" }).click();
  await expect(page.locator(".toast").last()).toContainText("saved and active");
  const rows = page.locator(".prompt-versions tbody tr");
  await expect(rows.first()).toContainText("spelling");
  await expect(rows.first()).toContainText("active");
  // Back to the version before.
  await rows.nth(1).getByRole("button", { name: "Activate" }).click();
  await expect(rows.nth(1)).toContainText("active");
});

test("an evaluation runs to the end and shows its results", async ({ page }) => {
  test.skip(REAL, "takes minutes on the real engine");
  await page.goto("/settings?tab=evaluation");
  const form = page.getByLabel("Start an evaluation");
  for (const c of ["retrieval", "tool use", "refusal", "long", "multi doc"]) await form.getByLabel(c).uncheck();
  await form.getByRole("button", { name: /Add a configuration/ }).click();
  await form.locator(".eval-config").nth(1).getByLabel("KV").selectOption("q8_0");
  await expect(form).toContainText("10 cases to run, 2 configurations");
  await form.getByRole("button", { name: "Start" }).click();
  await expect(page.getByRole("heading", { name: /Run #\d+/ })).toBeVisible();
  await expect(page.locator(".eval-run .status-badge").first()).toHaveText("done", { timeout: 20_000 });
  await expect(page.getByLabel("Summary")).toContainText("KV q8_0");
  await page.locator(".result-chip").first().click();
  await expect(page.locator(".result-detail")).toContainText("Checks");
  await page.getByRole("button", { name: "← All runs" }).click();
  await expect(page.getByLabel("Evaluation runs")).toContainText("done");
});

test("runs: filter, open a run, step through its timeline, replay it", async ({ page }) => {
  await page.goto("/runs?kind=chat");
  await expect(page.getByLabel("Kind")).toHaveValue("chat");
  const withFrames = page.locator(".runs-table tbody tr").filter({ has: page.locator("td:last-child:not(:has(.muted))") }).first();
  await withFrames.locator("a").first().click();
  await expect(page.getByRole("heading", { name: /Run #\d+/ })).toBeVisible();
  const tl = page.getByRole("slider", { name: "Token timeline" });
  await expect(tl).toBeVisible({ timeout: 20_000 });
  await tl.click({ position: { x: 40, y: 80 } });
  await tl.press("Home");
  await expect(page.locator(".token-facts h3")).toContainText("Token 1 of");
  await tl.press("ArrowRight");
  await expect(page.locator(".token-facts h3")).toContainText("Token 2 of");
  await expect(page.getByRole("img", { name: "Routing of token 2" })).toBeVisible();
  await expect(page.getByLabel("Aggregates")).toContainText("Where the time went");
  await page.getByRole("button", { name: "Replay" }).click();
  await expect(page.locator(".toast").last()).toContainText(/Replay #\d+|differs|another context mode/, { timeout: REAL ? 240_000 : 20_000 });
  if (!REAL) {
    await page.getByLabel("Replays").getByRole("link").last().click();
    await expect(page.getByLabel("Replays")).toContainText("identical");
  }
});

test("a run without a trace says so, and a cancelled run cannot be replayed", async ({ page }) => {
  test.skip(REAL, "fixture run ids");
  await page.goto("/runs/7");
  await expect(page.getByText("This run has no trace file")).toBeVisible();
  await expect(page.getByRole("button", { name: "Replay" })).toBeDisabled();
});

test("the System screen shows disk use and retention", async ({ page }) => {
  await page.goto("/system");
  const card = page.getByRole("region", { name: "Storage" });
  if (REAL) {
    // A real server's numbers vary; check what the card says, not the values.
    await expect(card).toContainText(/\d[\d.,]* ?[KMGT]?B · [\d,]+ runs?/);
    await expect(card).toContainText(/\d+ days?/);
    await expect(card).toContainText(/\d+ expired, \d+ unreferenced/);
  } else {
    await expect(card).toContainText("1.72 GB · 912 runs");
    await expect(card).toContainText("7 days");
    await expect(card).toContainText("37 expired, 2 unreferenced");
  }
});
