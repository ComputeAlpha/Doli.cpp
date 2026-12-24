import { expect, test } from "@playwright/test";
import { REAL } from "./env";

// The interface under each model the server can serve (qwen4_spec 4, Q7).
// Mock mode serves Qwen4 to browsers with the doli_mock_model cookie; each
// profile keeps its own state, so these do not disturb the Inkling flows.

// WebGL on SwiftShader, as in dashboard.spec.ts.
test.use({ launchOptions: { args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"] } });

test.describe("serving Qwen4 35B-A3B", () => {
  test.skip(REAL, "mock only: the real server serves one profile");
  test.describe.configure({ mode: "serial" });
  test.beforeEach(async ({ context, baseURL }) => {
    await context.addCookies([{ name: "doli_mock_model", value: "qwen4-35b-a3b", url: baseURL! }]);
  });

  test("the shell and System screen show the served model, its modes, caches and VS Code entry", async ({ page }) => {
    const errors: string[] = [];
    page.on("pageerror", (e) => errors.push(e.message));
    await page.goto("/system");
    await expect(page.getByTestId("served-model")).toHaveText("Qwen4 35B-A3B");
    const card = page.getByRole("region", { name: "Model" });
    await expect(card).toContainText("qwen4exp");
    await expect(card.getByRole("table", { name: "Context modes" })).toContainText("1,048,576");
    await expect(card).toContainText("Also configured: Inkling 2 Mini");
    await card.getByText("VS Code entry").click();
    // Agents run in the API mode (settings api.context_mode: 1m), not the chat mode.
    await expect(card.getByLabel("VS Code entry")).toContainText('"contextWindow": 1048576');
    await expect(card.getByLabel("VS Code entry")).toContainText('"reasoningEffortFormat": "chat-completions"');
    const modes = page.getByRole("group", { name: "Context mode" });
    await expect(modes.getByRole("button")).toHaveText(["64k", "256k", "1m"]);
    // From the recorded Qwen4 status (fixtures/qwen4): the drafter, the caches and the stage plan.
    await expect(page.getByRole("region", { name: "Drafter" })).toContainText("acceptance");
    await expect(page.getByRole("region", { name: "Session cache" })).toContainText("parked sessions");
    const plan = page.getByLabel("Placement plan");
    await expect(plan.getByRole("table", { name: "Stages" })).toContainText("TITAN V");
    await expect(plan).toContainText("experts on the CPU");
    expect(errors).toEqual([]);
  });

  test("settings offer Qwen4's modes, KV precision, efforts and image cap", async ({ page }) => {
    await page.goto("/settings");
    await expect(page.getByLabel(/^Context mode/)).toHaveValue("256k");
    await expect(page.getByLabel(/^Context mode/).locator("option")).toHaveText(["64k", "256k", "1m"]);
    await expect(page.getByLabel("KV precision").locator("option")).toHaveText(["auto"]);
    await expect(page.getByLabel("Think harder").locator("option")).toHaveText(["off", "low", "high", "xhigh"]);
    await expect(page.getByLabel("Agent context mode")).toHaveValue("1m");
    await expect(page.getByLabel("Agent reasoning effort")).toHaveValue("high");
    await expect(page.getByLabel("Top k")).toHaveValue("20");
    const img = page.getByLabel("Max tokens per image");
    await expect(img).toHaveValue("2116");
    await img.fill("3000");
    await expect(page.getByText("must be in [1, 2116]")).toBeVisible();
    await page.getByRole("button", { name: "Discard" }).click();
    await expect(page.getByText("Qwen4 35B-A3B's; the other model keeps its own")).toBeVisible();
  });

  test("a chat offers Qwen4's efforts and modes and marks answers another model wrote", async ({ page }) => {
    await page.goto("/chat/1");
    await expect(page.getByLabel("Reasoning effort").locator("option")).toHaveText(["default", "off", "low", "high", "xhigh"]);
    await expect(page.getByLabel("Context mode").locator("option").first()).toHaveText("64k");
    await expect(page.locator(".model-tag").first()).toHaveText("Inkling 2 Mini");
    await expect(page.getByRole("button", { name: "Attach image" })).toHaveAttribute("title", /at most 2116 tokens/);
    await expect(page.getByText("Think harder")).toBeVisible();
  });

  test("the dashboard draws 40 × 256 routing and the Qwen4 views instead of the loop", async ({ page }) => {
    await page.goto("/dashboard");
    await expect(page.getByRole("img", { name: /40 layer visits by 256 experts/ })).toBeVisible();
    await expect(page.getByLabel("Loop view", { exact: true })).toHaveCount(0);
    await expect(page.getByLabel("Tier hits", { exact: true })).toContainText(/experts found in VRAM/);
    await expect(page.getByLabel("Tier hits", { exact: true })).not.toContainText("— experts", { timeout: 10_000 });
    const qsa = page.getByLabel("QSA statistics", { exact: true });
    await expect(qsa.getByRole("img", { name: "Selection share by distance per QSA layer" })).toContainText("L39");
    await expect(qsa.getByRole("img", { name: /Attention entropy/ })).toBeVisible();
    await page.getByRole("button", { name: "History" }).click();
    await expect(page.getByLabel("Routing grid", { exact: true }).locator(".dash-head .mono")).toContainText(/\d+ runs · [\d,]+ tokens/);
    const graph = page.getByLabel("Expert graph", { exact: true });
    await expect(graph.getByLabel("Layer", { exact: true }).locator("option")).toHaveCount(40);
    await graph.getByLabel("Layer", { exact: true }).selectOption("33");
    await expect(graph.getByRole("group", { name: "Pass" })).toHaveCount(0);
    await expect(graph).toContainText("visit 33");
    await expect(page.getByLabel("Throughput", { exact: true })).toContainText("stage1");
  });

  test("runs show their model; a Qwen4 run's token and aggregates use version 2 frames", async ({ page }) => {
    await page.goto("/runs");
    await expect(page.locator(".runs-table tbody")).toContainText("Qwen4");
    await page.getByLabel("Model").selectOption("inkling-2-mini");
    await expect(page.locator(".runs-table tbody")).not.toContainText("Qwen4");
    await page.goto("/runs/1");
    await expect(page.getByText("Qwen4 35B-A3B").first()).toBeAttached();
    const tl = page.getByRole("slider", { name: "Token timeline" });
    await expect(tl).toBeVisible({ timeout: 20_000 });
    await tl.click({ position: { x: 40, y: 80 } });
    await tl.press("Home");
    await expect(page.locator(".token-facts")).toContainText("stage 1");
    await expect(page.locator(".token-facts")).toContainText("cold experts");
    await expect(page.getByRole("img", { name: "Routing of token 1" })).toBeVisible();
    await expect(page.getByLabel("Aggregates")).toContainText("Cold experts by layer");
    await expect(page.getByLabel("Aggregates")).toContainText("QSA selection by distance");
  });

  test("agent sessions: runs filter by source and session; a run shows its session", async ({ page }) => {
    await page.goto("/runs");
    await page.getByLabel("Source").selectOption("api");
    const rows = page.locator(".runs-table tbody tr");
    await expect(rows).toHaveCount(3);
    await expect(rows.first()).toContainText("· r3");
    await rows.first().getByRole("link", { name: /^#5/ }).click();
    await expect(page.getByText("Agent session")).toBeVisible();
    await expect(rows).toHaveCount(3);
    await rows.last().getByRole("link", { name: "#5" }).first().click();
    await expect(page).toHaveURL(/\/runs\/5$/);
    await expect(page.locator(".run-facts")).toContainText("reasoning");
    await page.getByText("Engine, sampling and timings").click();
    await expect(page.locator(".run-facts")).toContainText("round 1 · 3 requests");
  });

  test("the System screen says when the engine runs in the agents' mode", async ({ page }) => {
    await page.goto("/system");
    const card = page.getByRole("region", { name: "Context mode" });
    await expect(card.getByRole("note")).toHaveCount(0);
    // An agent request switches the engine up to the agents' mode (1m) and leaves the chats' default (256k).
    const r = await page.request.post("/v1/chat/completions", { data: { model: "x", messages: [{ role: "user", content: "hi" }] } });
    expect(r.ok()).toBe(true);
    await page.reload();
    await expect(card.getByRole("note")).toContainText("for agent requests");
    await expect(card.getByRole("note")).toContainText("256k");
    // A chat in 256k says the engine runs in 1m.
    await page.goto("/chat");
    await page.getByRole("button", { name: /new chat/i }).first().click();
    await expect(page.locator(".conv-controls")).toContainText("engine 1m");
    // Back to the chats' mode, so the later flows start where they expect.
    await page.goto("/system");
    await card.getByRole("button", { name: "256k" }).click();
    await card.getByRole("button", { name: "Switch" }).click();
    await expect(card.getByRole("note")).toHaveCount(0, { timeout: 15_000 });
  });

  test("a prompt version can be for Qwen4 only", async ({ page }) => {
    await page.goto("/settings?tab=prompts&name=summary");
    await page.getByRole("button", { name: "New version" }).click();
    await page.getByLabel("Prompt text").fill("Summarise briefly.");
    await page.getByLabel("Model").selectOption("qwen4-35b-a3b");
    await page.getByRole("button", { name: "Save version" }).click();
    await expect(page.locator(".prompt-versions tbody tr").first()).toContainText("Qwen4 35B-A3B");
  });
});

test("serving Inkling 2 Mini: the loop views, no Qwen4 views", async ({ page }) => {
  test.skip(REAL, "depends on the served model");
  await page.goto("/dashboard");
  await expect(page.getByRole("img", { name: /48 layer visits by 128 experts/ })).toBeVisible();
  await expect(page.getByLabel("Loop view", { exact: true })).toBeVisible();
  await expect(page.getByLabel("Tier hits", { exact: true })).toHaveCount(0);
  await page.goto("/system");
  await expect(page.getByTestId("served-model")).toHaveText("Inkling 2 Mini");
  await expect(page.getByRole("region", { name: "Drafter" })).toHaveCount(0);
  await expect(page.getByRole("group", { name: "Context mode" }).getByRole("button")).toHaveText(["32k", "64k", "128k"]);
});
