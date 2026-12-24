import { expect, test, type Page } from "@playwright/test";
import { REAL } from "./env";

async function newChat(page: Page, where: "ad hoc" | "Workshop") {
  await page.goto("/chat");
  const project = REAL ? /^New chat in / : "New chat in Workshop";
  await page.getByRole("button", { name: where === "ad hoc" ? "New ad hoc chat" : project }).first().click();
  await expect(page).toHaveURL(/\/chat\/\d+$/);
}

async function send(page: Page, text: string) {
  await page.getByLabel("Message").fill(text);
  await page.getByRole("button", { name: "Send" }).click();
}

test("an ad hoc turn streams, ends, and is stored", async ({ page }) => {
  await newChat(page, "ad hoc");
  await send(page, "Why do chains wear?");
  await expect(page.getByRole("button", { name: "Stop" })).toBeVisible();
  await expect(page.locator(".composer.spectrum-border")).toBeVisible();
  await expect(page.locator(".answer")).toContainText(REAL ? /\w/ : "friction", { timeout: REAL ? 120_000 : 30_000 });
  await expect(page.getByRole("button", { name: "Send" })).toBeVisible({ timeout: 30_000 });
  await expect(page.locator(".turn-foot")).toContainText("tok/s");
  // The stored history has the turn after a reload, and the chat took its title from the message.
  await page.reload();
  await expect(page.locator(".user-text")).toHaveText("Why do chains wear?");
  await expect(page.locator(".answer")).toContainText(REAL ? /\w/ : "friction");
  await expect(page.getByRole("navigation", { name: "Chats" })).toContainText("Why do chains wear?");
});

test("a project turn shows retrieval and tools, and a citation opens its source", async ({ page }) => {
  await newChat(page, "Workshop");
  await send(page, "What will a full service cost from January 2027?");
  await expect(page.getByText("Automatic retrieval")).toBeVisible({ timeout: 30_000 });
  await expect(page.getByRole("button", { name: "Send" })).toBeVisible({ timeout: REAL ? 180_000 : 60_000 });
  if (!REAL) await expect(page.locator(".answer")).toContainText("€96.12");
  // A live model usually cites; the automatic retrieval's passages are always there to open.
  const chip = page.locator(".answer .cite-chip:not(.missing)");
  if ((await chip.count()) > 0) await chip.first().click();
  else {
    await page.getByText("Automatic retrieval").click();
    await page.locator(".passage-row").first().click();
  }
  const panel = page.getByLabel("Citation source");
  await expect(panel).toBeVisible();
  await expect(panel.locator(".src-line.hit").first()).toBeVisible();
  await expect(panel.getByRole("link", { name: /Open in Library/ })).toHaveAttribute("href", /\/library\/\d+\?lines=\d+-\d+/);
  await page.keyboard.press("Escape");
  await expect(panel).toBeHidden();
});

test("stop cancels the turn and keeps the partial answer", async ({ page }) => {
  await newChat(page, "ad hoc");
  await send(page, "Tell me about chains");
  await expect(page.locator(".reasoning")).toBeVisible({ timeout: 30_000 });
  await page.getByRole("button", { name: "Stop" }).click();
  await expect(page.getByRole("button", { name: "Send" })).toBeVisible({ timeout: 10_000 });
  await expect(page.locator(".stop-note")).toHaveText("Cancelled.");
  await page.reload();
  await expect(page.locator(".user-text")).toHaveText("Tell me about chains");
  await expect(page.locator(".stop-note")).toHaveText("Cancelled.");
});

test("in-app navigation does not cancel a running turn", async ({ page }) => {
  await newChat(page, "Workshop");
  const path = new URL(page.url()).pathname;
  await send(page, "Cost of a full service?");
  await expect(page.getByText("Automatic retrieval")).toBeVisible({ timeout: 30_000 });
  await page.getByRole("navigation", { name: "Main" }).getByRole("link", { name: "System", exact: true }).click();
  await expect(page.getByRole("heading", { level: 1, name: "System" })).toBeVisible();
  await page.getByRole("navigation", { name: "Main" }).getByRole("link", { name: "Chat", exact: true }).click();
  // The chat list marks the chat as generating, and the answer still arrives.
  const item = page.getByRole("navigation", { name: "Chats" }).locator(`a[href="${path}"]`);
  await expect(item.getByLabel("generating")).toBeVisible();
  await item.click();
  await expect(page.locator(".turn-foot")).toBeVisible({ timeout: REAL ? 180_000 : 60_000 });
});

test("images can be attached and the chat's controls persist", async ({ page }) => {
  await newChat(page, "ad hoc");
  const png = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==", "base64");
  await page.locator('input[type="file"]').setInputFiles({ name: "dot.png", mimeType: "image/png", buffer: png });
  await expect(page.locator(".attachment img")).toHaveCount(1);
  await page.getByRole("button", { name: "Remove dot.png" }).click();
  await expect(page.locator(".attachment img")).toHaveCount(0);

  // The model's largest mode (Inkling 128k, Qwen4 1m); "high" is an effort of both.
  const mode = (await page.getByLabel("Context mode").locator("option").last().getAttribute("value"))!;
  await page.getByLabel("Context mode").selectOption(mode);
  await page.getByLabel("Reasoning effort").selectOption("high");
  await expect(page.getByLabel("Context mode")).toHaveValue(mode);
  await page.reload();
  await expect(page.getByLabel("Context mode")).toHaveValue(mode);
  await expect(page.getByLabel("Reasoning effort")).toHaveValue("high");
});
