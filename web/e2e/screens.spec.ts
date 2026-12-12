import { expect, test, type Page } from "@playwright/test";

// Every screen loads without a console error, a failed request or a
// Content-Security-Policy violation. Against doli-server (DOLI_E2E_BASE) this
// checks the production build under the server's real headers (M3.5).

test.use({ launchOptions: { args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"] } });

const SCREENS = ["/", "/chat", "/projects", "/library", "/runs", "/system", "/settings", "/dashboard", "/design", "/chat/999999", "/no-such-screen"];

function watch(page: Page) {
  const problems: string[] = [];
  page.on("console", (m) => {
    // A missing chat answers 404 on purpose; the browser logs the failed fetch.
    if (m.type() === "error" && !/status of 404/.test(m.text())) problems.push(`console: ${m.text()}`);
  });
  page.on("pageerror", (e) => problems.push(`page error: ${e.message}`));
  page.on("requestfailed", (r) => {
    // Aborted on purpose: queries cancelled by an unmount (StrictMode mounts
    // twice in development) and streams closed by navigation.
    if (r.failure()?.errorText !== "net::ERR_ABORTED") problems.push(`request failed: ${r.url()} ${r.failure()?.errorText}`);
  });
  return problems;
}

for (const path of SCREENS) {
  test(`screen ${path} loads cleanly`, async ({ page }) => {
    const problems = watch(page);
    await page.addInitScript(() => {
      document.addEventListener("securitypolicyviolation", (e) => console.error(`CSP: ${e.violatedDirective} ${e.blockedURI}`));
    });
    await page.goto(path);
    await expect(page.locator("#root")).not.toBeEmpty();
    await page.waitForLoadState("networkidle").catch(() => undefined); // live streams keep the network busy
    await page.waitForTimeout(500);
    if (path === "/dashboard") await expect(page.getByTestId("grid-fps")).toBeVisible();
    expect(problems).toEqual([]);
  });
}

test("a screen whose code cannot be loaded says so inside the shell, after one reload", async ({ page }) => {
  let blocked = 0;
  // The dashboard's chunk: a source module in development, a hashed file in a build.
  await page.route(/DashboardPage[^/]*\.(tsx|js)(\?.*)?$/, (route) => {
    blocked++;
    return route.abort();
  });
  let loads = 0;
  page.on("load", () => loads++);
  await page.goto("/dashboard");
  await expect(page.getByRole("heading", { name: "This screen needs a reload" })).toBeVisible({ timeout: 15_000 });
  expect(loads).toBe(2); // the first load and one automatic reload, no loop
  expect(blocked).toBeGreaterThanOrEqual(2);
  await expect(page.getByRole("navigation").first()).toBeVisible();
  await page.unrouteAll();
  await page.getByRole("button", { name: "Reload" }).click();
  await expect(page.getByTestId("grid-fps")).toBeVisible();
});
