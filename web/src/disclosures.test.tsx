// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { chromium } from "playwright-core";
import { afterEach, expect, it } from "vitest";
import { CopyCommand } from "./components/CopyCommand";
import { CopyValue } from "./components/CopyValue";

afterEach(cleanup);

it.each([
  { control: <CopyCommand argv={["app"]} />, label: "Command", value: "tenet app" },
  { control: <CopyValue name="Model revision" value="abc123" />, label: "Full value", value: "abc123" },
])("renders the $label as a focusable native disclosure", async ({ control, label, value }) => {
  const user = userEvent.setup();
  render(control);
  const summary = screen.getByText(label);
  const details = screen.getByText(value).closest("details")!;
  expect(details.firstElementChild).toBe(summary);
  expect(summary.tagName).toBe("SUMMARY");
  expect(summary.children).toHaveLength(0);
  expect(details.open).toBe(false);

  await user.tab();
  await user.tab();
  expect(document.activeElement).toBe(summary);
  await user.click(summary);
  expect(details.open).toBe(true);
  await user.click(summary);
  expect(details.open).toBe(false);
});

function chromeLaunchFailure(error: unknown, ci: string | undefined): string {
  if (!ci && error instanceof Error && error.message.includes("Chromium distribution 'chrome' is not found")) {
    return "Google Chrome is missing. Install it to run the forced-colors check.";
  }
  throw error;
}

it("allows only missing Chrome to skip the local forced-colors check", () => {
  const missing = new Error("browserType.launch: Chromium distribution 'chrome' is not found");
  expect(chromeLaunchFailure(missing, undefined)).toContain("Google Chrome is missing");
  expect(() => chromeLaunchFailure(missing, "true")).toThrow(missing);
  const crash = new Error("Browser closed unexpectedly");
  expect(() => chromeLaunchFailure(crash, undefined)).toThrow(crash);
});

it("paints the disclosure chevron in forced colors when closed and open", async ({ skip }) => {
  const { container } = render(<CopyCommand argv={["app"]} />);
  const browser = await chromium.launch({ channel: "chrome" }).catch((error: unknown) => {
    const reason = chromeLaunchFailure(error, process.env.CI);
    process.stderr.write(`${reason}\n`);
    return skip(reason);
  });
  try {
    const page = await browser.newPage({ forcedColors: "active" });
    await page.setContent(container.innerHTML);
    await page.addStyleTag({ path: "src/styles.css" });
    expect(await page.evaluate(() => matchMedia("(forced-colors: active)").matches)).toBe(true);

    const summary = page.locator("summary");
    for (const open of [false, true]) {
      if (open) await summary.click();
      expect(await page.locator("details[open]").count()).toBe(Number(open));
      // Hiding only the pseudo-element preserves layout and isolates its painted pixels.
      const visible = await summary.screenshot();
      const hidden = await summary.screenshot({ style: "summary::before { visibility: hidden }" });
      expect(visible.equals(hidden), open ? "open" : "closed").toBe(false);
    }
  } finally {
    await browser.close();
  }
}, 60000);
