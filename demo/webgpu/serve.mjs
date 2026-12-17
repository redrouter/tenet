// Minimal static server, no special headers (like the recommended hosting): demo files at /,
// and, if given, a local model directory at /model/ (for prove.html). Usage: node serve.mjs [model_dir] [port]
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript",
  ".json": "application/json", ".wasm": "application/wasm", ".css": "text/css" };

// True only for paths strictly under root (not root itself, not a sibling like `${root}x`).
export function inside(root, file) {
  return path.resolve(file).startsWith(path.resolve(root) + path.sep);
}

export function serve(modelDir, port = 8765) {
  const server = http.createServer((req, res) => {
    const url = decodeURIComponent(new URL(req.url, "http://x").pathname);
    const local = modelDir && url.startsWith("/model/");
    const [root, rel] = local ? [modelDir, url.slice(7)] : [here, url.slice(1) || "index.html"];
    const file = path.resolve(root, rel);
    if (!inside(root, file) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
      res.writeHead(404).end();
      return;
    }
    res.writeHead(200, {
      "Content-Type": TYPES[path.extname(file)] ?? "application/octet-stream",
      "Content-Length": fs.statSync(file).size,
    });
    fs.createReadStream(file).pipe(res);
  });
  return new Promise((ok) => server.listen(port, "127.0.0.1", () => ok(server)));
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const [modelDir, port] = process.argv.slice(2);
  await serve(modelDir && path.resolve(modelDir), Number(port ?? 8765));
  console.log(`http://127.0.0.1:${port ?? 8765}/`);
}
