import { expect, test } from "@playwright/test";

const API_ORIGIN = "http://127.0.0.1:8000";

test.describe("Smoke tests", () => {
  test.beforeEach(async ({ page }) => {
    // Keep E2E completely isolated from external auth and live backend calls.
    await page.route("https://login.microsoftonline.com/**", (route) =>
      route.abort("blockedbyclient")
    );
    await page.route(`${API_ORIGIN}/health`, (route) =>
      route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          status: "healthy",
          application: "Enterprise Knowledge Assistant",
          environment: "test",
          version: "0.1.0"
        })
      })
    );
  });

  test("loads application shell, shows SYSTEM ONLINE, and navigates between views", async ({
    page
  }) => {
    await page.goto("/");

    await expect(page.getByText("EVIDEN")).toBeVisible();
    await expect(page.getByText("SYSTEM ONLINE")).toBeVisible();
    await expect(page.getByText("Guest session")).toBeVisible();

    await page.getByRole("button", { name: "Structured Extraction" }).click();
    await expect(page.getByRole("heading", { name: "Structured Extraction" })).toBeVisible();

    await page.getByRole("button", { name: "Document Library" }).click();
    await expect(page.getByRole("heading", { name: "Your document library" })).toBeVisible();

    await page.getByRole("button", { name: "AI Research" }).click();
    await expect(page.getByPlaceholder(/Ask anything about your enterprise documents/i)).toBeVisible();
  });

  test("handles /health failure gracefully with SYSTEM STATUS fallback", async ({ page }) => {
    await page.route(`${API_ORIGIN}/health`, (route) =>
      route.abort("connectionrefused")
    );

    await page.goto("/");
    await expect(page.getByText("SYSTEM STATUS")).toBeVisible();
    await expect(page.getByText("SYSTEM ONLINE")).not.toBeVisible();
  });

  test("opens and closes mobile navigation drawer", async ({ page }) => {
    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto("/");

    const openMenu = page.getByRole("button", { name: "Open navigation" });
    await expect(openMenu).toBeVisible();
    await openMenu.click();

    const closeMenu = page.getByRole("button", { name: "Close navigation" });
    await expect(closeMenu).toBeVisible();
    await closeMenu.click();
    await expect(page.locator("aside.sidebar")).not.toHaveClass(/sidebar-open/);
  });
});
