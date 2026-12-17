// Headless Chrome run of prove.html; prints the JSON result.
// Usage: node prove.mjs <model_dir> <vector.json under demo dir> "<prompt>" [alpha] [max_new]
import path from "node:path";
import puppeteer from "puppeteer-core";
import { serve } from "./serve.mjs";

const [modelDir, vector, prompt, alpha, maxNew] = process.argv.slice(2);
if (!prompt) throw new Error("usage: node prove.mjs <model_dir> <vector.json> <prompt> [alpha] [max_new]");
const chrome = process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const server = await serve(path.resolve(modelDir), 8765);
const browser = await puppeteer.launch({
  executablePath: chrome,
  headless: true,
  args: ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--no-first-run", "--no-default-browser-check"],
});
try {
  const page = await browser.newPage();
  page.on("console", (m) => process.stderr.write(`[page] ${m.text()}\n`));
  const qs = new URLSearchParams({ prompt, vector, max_new: maxNew ?? "40" });
  if (alpha) qs.set("alpha", alpha);
  await page.goto(`http://127.0.0.1:8765/prove.html?${qs}`);
  await page.waitForFunction("window.__result !== undefined", { timeout: 15 * 60 * 1000, polling: 1000 });
  const result = await page.evaluate("window.__result");
  result.browser = await browser.version();
  console.log(JSON.stringify(result));
  if (result.error) process.exitCode = 1;
} finally {
  await browser.close();
  server.close();
}
