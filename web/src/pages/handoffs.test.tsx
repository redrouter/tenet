import type { Client } from "../api/client";
import type { Job } from "../api/types";
import { expect, it, vi } from "vitest";
import type { ModelSpec } from "../api/workspace";
import { linkedStack, preferredModel, stackQuery, workspaceSelection } from "./useWorkspace";

const file = { name: "Tea Leaf", behavior_digest: "tea", binding: { source: { hf_repo: "garden", revision: "spring" } } };
const models = ["winter", "spring"].map((revision) => ({ repo: "garden", revision, name: revision } as ModelSpec));

it("prefers a file's exact binding, and requires a choice for unknown bindings", () => {
  expect(preferredModel(file, models, "winter")).toBe("spring");
  expect(preferredModel(file, models.slice(0, 1), "winter")).toBeUndefined();
  expect(preferredModel({ name: "legacy" }, models, "winter")).toBeUndefined();
  expect(preferredModel(undefined, models, "spring")).toBe("spring");
  expect(preferredModel(undefined, models)).toBe("winter");
});

it("distinguishes pending, empty, failed and replaced files, and accepts old name-only links", () => {
  expect(workspaceSelection(null, null, null).status).toBe("loading");
  expect(workspaceSelection("failed", null, null).status).toBe("error");
  expect(workspaceSelection({ files: [] }, null, null).status).toBe("empty");
  expect(workspaceSelection({ files: [file] }, file.name, "old").status).toBe("stale");
  expect(workspaceSelection({ files: [file] }, file.name, null).initialFile).toBe(file.name);
});

it("round trips ordered stack identities and rejects incomplete links", () => {
  const rows = ["0.5", "1"].map((strength) => ({ file: file.name, digest: "tea", strength }));
  const query = stackQuery(rows);
  expect(linkedStack(query, [file])).toEqual(rows);
  query.append("file", file.name);
  expect(linkedStack(query, [file])).toBeNull();
});

it("shares one terminal read per attempt and isolates late responses after requeue", async () => {
  const { terminalResult } = await import("../jobs/useJob");
  let finish!: (data: string) => void;
  const result = vi.fn().mockReturnValueOnce(new Promise<string>((resolve) => { finish = resolve; })).mockResolvedValue("second");
  const client = { jobResult: result } as unknown as Client;
  const job = { id: "tea", attempt: 1 } as Job;
  const old = terminalResult(client, job);
  expect(terminalResult(client, job)).toBe(old);
  const next = { ...job, attempt: 2 };
  expect(await terminalResult(client, next)).toBe("second");
  finish("first");
  expect(await old).toBe("first");
  expect(await terminalResult(client, next)).toBe("second");
  expect(result).toHaveBeenCalledTimes(2);
});
