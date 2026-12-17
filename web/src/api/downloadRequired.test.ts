import { describe, expect, it } from "vitest";
import { ApiError, createClient, downloadRequired } from "./client";

const detail = { code: "download_required", model: "example", repo: "org/example", revision: "abc", download_bytes: 1e9 };

describe("download confirmation", () => {
  it("recognizes the 409 download bodies and nothing else", () => {
    expect(downloadRequired(new ApiError(409, JSON.stringify({ detail }), "/api/jobs"))).toEqual(detail);
    const cacheOnly = { ...detail, code: "model_not_downloaded" };
    expect(downloadRequired(new ApiError(409, JSON.stringify({ detail: cacheOnly }), "/api/jobs"))).toEqual(cacheOnly);
    expect(downloadRequired(new ApiError(409, JSON.stringify({ detail: "busy" }), "/api/jobs"))).toBeNull();
    expect(downloadRequired(new ApiError(400, JSON.stringify({ detail }), "/api/jobs"))).toBeNull();
    expect(downloadRequired(new ApiError(409, "not json", "/api/jobs"))).toBeNull();
    expect(downloadRequired(new Error("x"))).toBeNull();
  });

  it("sends confirm_download only when asked", async () => {
    const bodies: unknown[] = [];
    const fetchFn = (async (_url: string, init: RequestInit) => {
      bodies.push(JSON.parse(String(init.body)));
      return new Response(JSON.stringify({ id: "j1" }), { status: 200 });
    }) as unknown as typeof fetch;
    const client = createClient({ fetch: fetchFn, token: () => null });
    await client.createJob(["eval"]);
    await client.createJob(["eval"], "label", true);
    expect(bodies).toEqual([{ argv: ["eval"] }, { argv: ["eval"], label: "label", confirm_download: true }]);
  });
});
