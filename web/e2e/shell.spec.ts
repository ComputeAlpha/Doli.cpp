import { expect, test } from "@playwright/test";
import { REAL } from "./env";

test("the shell loads, shows status and reaches every screen", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => m.type() === "error" && errors.push(m.text()));

  await page.goto("/");
  await expect(page).toHaveURL(/\/chat$/);
  const dock = page.getByLabel("System status");
  await expect(dock.getByText("ready").first()).toBeVisible();

  for (const name of ["Projects", "Library", "Dashboard", "Runs", "System", "Settings", "Chat"]) {
    await page.getByRole("navigation", { name: "Main" }).getByRole("link", { name, exact: true }).click();
    await expect(page.getByRole("heading", { level: 1, name })).toBeVisible();
  }
  // The live feed is shared and open: the dock shows a TPS reading.
  await expect(dock.getByText("TPS")).toBeVisible();
  expect(errors).toEqual([]);
});

test("the spectrum sweeps, and is steady with reduced motion", async ({ page }) => {
  await page.goto("/design");
  const bar = page.getByRole("progressbar", { name: "Example progress" });
  expect(await bar.evaluate((el) => getComputedStyle(el).animationName)).toBe("spectrum-sweep");
  await page.emulateMedia({ reducedMotion: "reduce" });
  expect(await bar.evaluate((el) => getComputedStyle(el).animationName)).toBe("none");
  expect(await bar.evaluate((el) => getComputedStyle(el).backgroundColor)).toBe("rgb(0, 229, 255)");
});

test("a chat stream replays through the mock with the contract's framing", async ({ page }) => {
  test.skip(REAL, "mock only: posts to a recorded chat id");
  await page.goto("/");
  const result = await page.evaluate(async () => {
    const r = await fetch("/api/chats/1/messages", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ content: "hi" }) });
    const text = await r.text();
    return { status: r.status, job: r.headers.get("X-Job-Id"), last: text.trim().split("\n\n").at(-1) ?? "" };
  });
  expect(result.status).toBe(200);
  expect(result.job).toMatch(/^\d+$/);
  expect(result.last).toContain("event: done");
});
