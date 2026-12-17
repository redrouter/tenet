// Headless Chrome check of the static demo page (see README). Prints one JSON object, exit 1 on failure.
// Usage: node check_ui.mjs <reference.json> [max_new], reference = a `reference.py generate` output for
// the original graph. CHROME: browser path. CHROME_PROFILE: reuse a profile that holds the download.
import fs from "node:fs";
import puppeteer from "puppeteer-core";
import { serve } from "./serve.mjs";

const ref = JSON.parse(fs.readFileSync(process.argv[2] ?? "", "utf8"));
const maxNew = Number(process.argv[3] ?? ref.max_new);
const url = "http://127.0.0.1:8766/index.html";
const checks = {};
const server = await serve(null, 8766);
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME ?? "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  headless: true, userDataDir: process.env.CHROME_PROFILE, args: ["--enable-unsafe-webgpu", "--no-first-run"],
});
const until = (p, want, ms) => p.waitForFunction((w) => [w, "error"].includes(window.__demo?.status),
  { timeout: ms, polling: 500 }, want).then(() => p.evaluate(() => window.__demo))
  .then((demo) => { if (demo.error) throw new Error(demo.error); return demo; });
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

try {
  const bare = await browser.newPage();
  await bare.evaluateOnNewDocument(() => Object.defineProperty(Navigator.prototype, "gpu", { get: () => undefined }));
  await bare.goto(url);
  await until(bare, "unsupported", 30000);
  checks.no_webgpu_message = await bare.evaluate(() => !document.getElementById("unsupported").hidden
    && document.getElementById("notice").hidden && /Chrome/.test(document.getElementById("unsupported").textContent));

  const page = await browser.newPage();
  const requested = [];
  page.on("request", (r) => requested.push(r.url()));
  page.on("console", (m) => process.stderr.write(`[page] ${m.text()}\n`));
  await page.goto(url);
  await until(page, "idle", 60000);
  checks.size_notice = await page.evaluate(() => /MB/.test(document.getElementById("size").textContent));
  checks.no_download_before_click = !requested.some((u) => u.includes("huggingface.co") || u.endsWith(".wasm"));
  await page.click("#downloadBtn");
  await until(page, "ready", 60 * 60 * 1000);
  checks.progress_full = await page.$eval("#progress", (e) => e.value === 1);
  await page.$eval("#prompt", (e, v) => { e.value = v; }, ref.prompt);
  await page.$eval("#maxNew", (e, v) => { e.value = String(v); }, maxNew);
  await page.click("#run");
  const { last } = await until(page, "done", 30 * 60 * 1000);
  [last.stock.text, last.steered.text] = await page.$$eval("pre#stock, pre#steered", (e) => e.map((x) => x.textContent));
  checks.prompt_tokens_match_reference = same(last.prompt_tokens, ref.prompt_tokens);
  checks.outputs_differ = !same(last.stock.tokens, last.steered.tokens);
  checks.stock_matches_reference = same(last.stock.tokens, ref.tokens.slice(0, maxNew));
  checks.differences_highlighted = (await page.$$eval("#steered .d", (s) => s.length)) > 0;
  console.log(JSON.stringify({ browser: await browser.version(), ...last, checks }));
  if (!Object.values(checks).every(Boolean)) process.exitCode = 1;
} catch (e) {
  console.log(JSON.stringify({ error: String(e?.message ?? e), checks }));
  process.exitCode = 1;
} finally {
  await browser.close();
  server.close();
}
