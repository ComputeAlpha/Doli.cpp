import { expect, test } from "@playwright/test";
import { REAL } from "./env";

// WebGL in headless Chromium runs on SwiftShader (software). Frame rates here
// show the render path keeps up; the 60 fps target on real GPUs is checked by
// hand with the fps readout in the dashboard header.
test.use({ launchOptions: { args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"] } });

test("the live routing grid holds 55+ fps while frames arrive", async ({ page }) => {
  await page.goto("/dashboard");
  await expect(page.locator(".dash-status")).toContainText("live");
  const shown = page.getByLabel("Routing grid", { exact: true }).locator(".dash-head .mono");
  if (!REAL) await expect(shown).not.toHaveText("0 tokens shown", { timeout: 10_000 });
  // Let the loop settle, then read the fps over several seconds.
  await page.waitForTimeout(2500);
  const readings: number[] = [];
  for (let i = 0; i < 4; i++) {
    await page.waitForTimeout(1000);
    readings.push(parseInt((await page.getByTestId("grid-fps").textContent()) ?? "0", 10));
  }
  console.log(`routing grid fps: ${readings.join(", ")}`);
  // Software GL (SwiftShader) shares the CPU with the other flows: one slow
  // second can dip; the median says whether the render loop keeps up.
  const median = [...readings].sort((a, b) => a - b)[Math.floor(readings.length / 2)] ?? 0;
  expect(median).toBeGreaterThanOrEqual(55);
  expect(Math.min(...readings)).toBeGreaterThanOrEqual(45);
  await page.locator(".routing-canvas").hover({ position: { x: 400, y: 150 } });
  await expect(page.locator(".routing-panel .dash-tip")).toContainText(/visit \d+ · layer \d+/);
});

test("history, token classes and the expert graph's layer visits", async ({ page }) => {
  await page.goto("/dashboard");
  await page.getByRole("button", { name: "History" }).click();
  await expect(page.getByLabel("Routing grid", { exact: true }).locator(".dash-head .mono")).toContainText(/\d+ runs · \d+ tokens/);
  await page.getByLabel("Token class").selectOption("reasoning");
  if (!REAL) await expect(page.getByLabel("Routing grid", { exact: true }).locator(".dash-head .mono")).toContainText("582 tokens");
  const graph = page.getByLabel("Expert graph", { exact: true });
  const { model } = (await (await page.request.get("/api/system")).json()) as { model?: { loop?: boolean } };
  if (model?.loop === false) {
    // Qwen4: no loop, one visit per layer, no pass buttons.
    await graph.getByLabel("Layer", { exact: true }).selectOption("33");
    await expect(graph.getByRole("group", { name: "Pass" })).toHaveCount(0);
    await expect(graph).toContainText("visit 33");
    return;
  }
  await graph.getByLabel("Layer", { exact: true }).selectOption("9");
  await graph.getByRole("button", { name: "pass 3" }).click();
  await expect(graph).toContainText("visit 33");
  await graph.getByLabel("Layer", { exact: true }).selectOption("20");
  await expect(graph.getByRole("group", { name: "Pass" })).toHaveCount(0);
  await expect(graph).toContainText("visit 44");
});

test("a stored run as the source: timeline, loop, memory and playback", async ({ page }) => {
  test.skip(REAL, "fixture run ids");
  await page.goto("/dashboard?run=1");
  await expect(page.getByLabel("Token timeline", { exact: true })).toContainText("236 tokens");
  await expect(page.getByLabel("Loop view", { exact: true })).toContainText(/\d+ Tier B tokens/);
  await expect(page.getByLabel("Memory", { exact: true })).toContainText("rows");
  await page.locator(".timeline-gl").hover({ position: { x: 300, y: 100 } });
  await expect(page.getByLabel("Token timeline", { exact: true }).locator(".dash-tip")).toContainText(/token \d+ · pos \d+/);
  await page.getByRole("button", { name: "Play run" }).click();
  await expect(page.getByLabel("Routing grid", { exact: true }).locator(".dash-head .mono")).not.toHaveText("0 tokens shown");
  await page.getByRole("button", { name: "Stop" }).click();
  // Back to live from the source menu.
  await page.getByLabel("Source").selectOption("");
  await expect(page).toHaveURL(/\/dashboard$/);
});

test("throughput by context mode, and a point opens its run", async ({ page }) => {
  await page.goto("/dashboard");
  const panel = page.getByLabel("Throughput", { exact: true });
  await expect(panel.locator("circle.pt").first()).toBeVisible();
  // Other flows add runs in other modes meanwhile, so name the filter and click the point itself.
  await panel.getByRole("group", { name: "Context mode filter" }).getByRole("button", { name: REAL ? /k$/ : "64k" }).first().click();
  await panel.locator("circle.pt").first().dispatchEvent("click");
  await expect(page).toHaveURL(/\/runs\/\d+$/);
});
