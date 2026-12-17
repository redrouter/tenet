// Run: cd demo/webgpu && npm ci && node --test. Ties index.html's import map, pins.js,
// the lockfile-installed runtime and the committed patched graph together.
import test from "node:test";
import assert from "node:assert/strict";
import crypto from "node:crypto";
import fs from "node:fs";
import { MODEL_FILES, RUNTIME_FILES } from "./pins.js";

const here = new URL(".", import.meta.url);
const read = (p) => fs.readFileSync(new URL(p, here));
const html = read("index.html").toString();
const importMap = JSON.parse(html.match(/<script type="importmap">([\s\S]*?)<\/script>/)[1]);
const pkg = JSON.parse(read("package.json"));

test("the import map carries the pinned URLs and integrity hashes", () => {
  assert.equal(importMap.imports["onnxruntime-web"], RUNTIME_FILES.ort.url);
  assert.equal(importMap.imports["@huggingface/tokenizers"], RUNTIME_FILES.tokenizers.url);
  for (const key of ["ort", "ortGlue", "tokenizers"]) {
    assert.equal(importMap.integrity[RUNTIME_FILES[key].url], RUNTIME_FILES[key].integrity, key);
  }
  for (const f of Object.values(RUNTIME_FILES)) {
    const [, name, version] = f.url.match(/npm\/(@?[^@]+)@([^/]+)\//);
    assert.equal(pkg.dependencies[name], version, `${name} version in package.json`);
  }
});

const installed = fs.existsSync(new URL("node_modules/onnxruntime-web/package.json", here));
test("pinned SRI hashes match the lockfile-installed runtime", { skip: !installed && "run npm ci first" }, () => {
  for (const [key, f] of Object.entries(RUNTIME_FILES)) {
    const bytes = read(`node_modules/${f.local}`);
    assert.equal(`sha384-${crypto.createHash("sha384").update(bytes).digest("base64")}`, f.integrity, key);
    if (f.size) assert.equal(bytes.length, f.size, key);
  }
});

test("the committed patched graph matches its pinned size and SHA-256", () => {
  const bytes = read(MODEL_FILES.decoderGraph.url);
  assert.deepEqual([bytes.length, crypto.createHash("sha256").update(bytes).digest("hex")],
    [MODEL_FILES.decoderGraph.size, MODEL_FILES.decoderGraph.sha256]);
});

// Exercise the download helper without starting the DOM or importing the model runtime.
test("a corrupt cached hash is evicted and refetched once, with progress rolled back", async () => {
  const { runInNewContext } = await import("node:vm");
  const { sha256hex } = await import("./tenetfile.js");
  const source = read("demo.js").toString().match(/async function fetchPinned[\s\S]*?\n}\n/)[0];
  const good = new Uint8Array([1, 2, 3]);
  const file = { url: "https://example.test/model", size: 3, sha256: await sha256hex(good) };
  for (const networkGood of [true, false]) {
    let entry = new Response(new Uint8Array(3)), fetches = 0, deletes = 0, puts = 0, progress = 0;
    const cache = {
      match: async () => entry,
      delete: async () => { deletes++; entry = undefined; },
      put: async () => { puts++; },
    };
    const download = runInNewContext(`${source}; fetchPinned`, {
      caches: { open: async () => cache }, Uint8Array, Response, sha256hex,
      fetch: async () => { fetches++; return new Response(networkGood ? good : new Uint8Array(3)); },
    });
    const result = download(file, (n) => { progress += n; });
    if (networkGood) assert.deepEqual(Array.from(await result), Array.from(good));
    else await assert.rejects(result, /has SHA-256/);
    assert.equal(fetches, 1);
    assert.equal(deletes, networkGood ? 1 : 2);
    assert.equal(puts, networkGood ? 1 : 0);
    assert.equal(progress, file.size);
  }
});
