import { renderToStaticMarkup } from "react-dom/server";
import { MemoryRouter } from "react-router";
import { afterAll, beforeAll, expect, vi } from "vitest";
import { JobsProvider } from "../jobs/JobsProvider";
let enabled = false;

vi.mock("./Concept/useLoad", async (original) => ({
  ...await original<typeof import("./Concept/useLoad")>(),
  useLoad: (_load: unknown, key: string) => {
    const source = { hf_repo: "example/base", revision: "fixture" };
    const files = ["first", "linked"].map((name) => ({
      name: name + ".tenet.safetensors", behavior_digest: name, binding: { source },
    }));
    const values: Record<string, unknown> = {
      files: { files }, workspace: { root: "/sample" },
      inference: { enabled, model: "served" },
      models: [
        { name: "first", repo: "example/first", revision: "fixture" },
        { name: "base", repo: source.hf_repo, revision: source.revision },
        { name: "served", repo: "example/served", revision: "fixture" },
      ],
    };
    return [values[key] ?? null, () => {}];
  },
}));

beforeAll(() => vi.stubGlobal("location", new URL("http://localhost/")));
afterAll(() => vi.unstubAllGlobals());

export function renderPage(page: React.ReactNode, url = "/", served = false) {
  enabled = served;
  try {
    return renderToStaticMarkup(<MemoryRouter initialEntries={[url]}><JobsProvider>{page}</JobsProvider></MemoryRouter>);
  } finally { enabled = false; }
}

export function checkSettings(markup: string, settings: string, fields: string[]) {
  const disclosure = markup.split(`<details><summary>${settings} settings</summary>`)[1];
  if (!disclosure) throw new Error(`Missing ${settings} settings`);
  const [controls, ...after] = disclosure.split("</details>");
  for (const field of fields) expect(controls).toContain(field);
  expect(after.join("</details>")).toContain('type="submit"');
}
