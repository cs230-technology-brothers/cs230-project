import { defineConfig, devices } from "@playwright/test";

// Runs against the running stack (`just stack-up`); `just web-e2e` starts it in the Playwright container.
export default defineConfig({
  testDir: "e2e",
  // The screenshot passes in e2e/shots run only through `just web-shots`.
  testMatch: process.env["ROGUE_E2E_SHOTS"] ? "shots/*.shots.ts" : "**/*.spec.ts",
  outputDir: "test-results",
  reporter: [["list"]],
  fullyParallel: false,
  workers: 1,
  use: {
    baseURL: process.env["ROGUE_E2E_URL"] ?? "http://localhost:8080",
    trace: "off",
  },
  projects: [
    {
      name: "chromium",
      use: {
        ...devices["Desktop Chrome"],
        // The container runs as the host uid without the sandbox's privileges; the page under test is our own.
        launchOptions: { args: ["--no-sandbox"] },
      },
    },
  ],
});
