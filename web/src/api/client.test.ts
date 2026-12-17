import { describe, expect, it } from "vitest";
import { ApiError, SSEParser, TOKEN_KEY, createClient, createRequest, readToken } from "./client";
import type { Job, JobEvent } from "./types";

const job = { id: "j1", argv: ["inspect", "a.tenet.safetensors"], state: "queued", finished: null } as unknown as Job;
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });

function fake(respond: () => Response, token: string | null = null, base = "") {
  const calls: { url: string; method: string; headers: Headers; body: unknown }[] = [];
  const fetchFn = (async (url: string, init: RequestInit) => {
    const body = init.body === undefined ? undefined : JSON.parse(String(init.body));
    calls.push({ url, method: init.method ?? "GET", headers: new Headers(init.headers), body });
    return respond();
  }) as unknown as typeof fetch;
  return { calls, client: createClient({ fetch: fetchFn, token: () => token, base }) };
}

describe("api client", () => {
  it("sends the bearer token when one is set, and only then", async () => {
    const a = fake(() => json({ ok: true, version: "0", device: "cpu" }), "s3cret");
    expect(await a.client.health()).toEqual({ ok: true, version: "0", device: "cpu" });
    expect(a.calls[0]?.headers.get("Authorization")).toBe("Bearer s3cret");
    const b = fake(() => json({ jobs: [job] }));
    expect(await b.client.listJobs(20)).toEqual([job]);
    expect(b.calls[0]?.url).toBe("/api/jobs?limit=20");
    expect(b.calls[0]?.headers.get("Authorization")).toBeNull();
  });

  it("uses the documented methods, paths and bodies", async () => {
    const { calls, client } = fake(() => json(job), null, "http://h");
    await client.createJob(job.argv, "demo");
    await client.createJob(["--version"]);
    await client.getJob("a/b");
    await client.cancelJob("j1");
    await client.requeueJob("j1");
    await client.jobResult("j1");
    expect(calls.map((c) => `${c.method} ${c.url}`)).toEqual([
      "POST http://h/api/jobs",
      "POST http://h/api/jobs",
      "GET http://h/api/jobs/a%2Fb",
      "POST http://h/api/jobs/j1/cancel",
      "POST http://h/api/jobs/j1/requeue",
      "GET http://h/api/jobs/j1/result",
    ]);
    expect(calls[0]?.body).toEqual({ argv: job.argv, label: "demo" });
    expect(calls[1]?.body).toEqual({ argv: ["--version"] });
    expect(calls[0]?.headers.get("Content-Type")).toBe("application/json");
  });

  it("raises ApiError with the status and body", async () => {
    const err = await fake(() => new Response("no such job", { status: 404 })).client.getJob("x").catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err).toMatchObject({ status: 404, body: "no such job" });
  });

  it("shares one authenticated request that leaves raw uploads without a JSON Content-Type", async () => {
    const seen: Headers[] = [];
    const request = createRequest({
      base: "http://h",
      token: () => "t",
      fetch: (async (_url: string, init: RequestInit) => {
        seen.push(new Headers(init.headers));
        return json({});
      }) as unknown as typeof fetch,
    });
    await request("/api/upload", { method: "POST", body: "raw bytes", headers: { "X-Extra": "1" } });
    expect(seen[0]?.get("Content-Type")).toBeNull();
    expect(seen[0]?.get("X-Extra")).toBe("1");
    expect(seen[0]?.get("Authorization")).toBe("Bearer t");
    expect(seen[0]?.get("Accept")).toBe("application/json");
  });

  it("streams events from a body split into small chunks", async () => {
    const text =
      'data: {"type":"state","state":"running"}\n\n: keepalive\n\n' +
      'data: {"type":"progress","step":1,"total":4}\r\n\r\ndata: {"type":"log","line":"hi"}\n\n';
    const bytes = new TextEncoder().encode(text);
    const body = () =>
      new ReadableStream<Uint8Array>({
        start(c) {
          for (let i = 0; i < bytes.length; i += 7) c.enqueue(bytes.slice(i, i + 7));
          c.close();
        },
      });
    const { calls, client } = fake(() => new Response(body()), "t");
    const events: JobEvent[] = [];
    await client.streamEvents("j1", (e) => events.push(e));
    expect(calls[0]?.url).toBe("/api/jobs/j1/events");
    expect(calls[0]?.headers.get("Authorization")).toBe("Bearer t");
    expect(calls[0]?.headers.get("Accept")).toBe("text/event-stream");
    expect(events.map((e) => e.type)).toEqual(["state", "progress", "log"]);
    expect(events[1]).toMatchObject({ step: 1, total: 4 });
  });

  it("skips and counts frames that are not JSON events instead of ending the stream", async () => {
    const text = 'data: {oops\n\ndata: {"type":"log","line":"a"}\n\ndata: 3\n\ndata: {"type":"log","line":"b"}\n\n';
    const { client } = fake(() => new Response(text));
    const events: JobEvent[] = [];
    expect(await client.streamEvents("j1", (e) => events.push(e))).toBe(2);
    expect(events.map((e) => e.line)).toEqual(["a", "b"]);
  });

  it("parses multi-line data and a CRLF split across chunks", () => {
    const p = new SSEParser();
    expect(p.feed("data: a\ndata:b\r")).toEqual([]);
    expect(p.feed("\n\r\n")).toEqual(["a\nb"]);
  });

  it("reads and trims the stored token", () => {
    expect(readToken({ getItem: (k) => (k === TOKEN_KEY ? "  abc \n" : null) })).toBe("abc");
    expect(readToken({ getItem: () => "  " })).toBeNull();
    expect(readToken(undefined)).toBeNull();
  });
});

it("uses authenticated catalog reads and uploads the selected file's unchanged bytes", async () => {
  const { createWorkspaceClient } = await import("./workspace");
  const calls: string[] = [], file = new File(['["A cup of tea"]'], "tea & mint.json");
  const input = { kind: "prompt-list", name: file.name, value: "/sample/prompts/tea & mint.json", source: "workspace" };
  const client = createWorkspaceClient({ token: () => "fixture", fetch: async (path, init) => {
    calls.push(String(path));
    expect(new Headers(init?.headers).get("Authorization")).toBe("Bearer fixture");
    if (init?.method === "POST") {
      expect(init.body).toBe(file);
      return json({ input });
    }
    return json({}, 404);
  } });
  expect(await Promise.all([client.methods(), client.exportTargets(), client.inputs()])).toEqual([undefined, undefined, undefined]);
  expect(await client.uploadInput("prompt-list", file)).toEqual(input);
  expect(calls).toEqual(["/api/methods", "/api/export-targets", "/api/inputs", "/api/inputs/prompt-list?filename=tea+%26+mint.json"]);
});
