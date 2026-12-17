import { MemoryRouter } from "react-router";
import { renderToStaticMarkup as html } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { createWorkspaceClient, failureReport, type ConceptDoc, type ConceptEntry } from "../../api/workspace";
import { PAGES } from "../routes";
import { ConceptDetail, ConceptPage, ImportReportView, SideView } from "./ConceptPage";
import { countStatus, describeFailure, effect, groupConcepts, importArgv, importKindFor, languageName, visibleItems } from "./concepts";
import * as loader from "./useLoad";

afterEach(() => vi.restoreAllMocks());

const items = (n: number) => Array.from({ length: n }, (_, i) => ({ id: `p${i}`, text: `Write a short poem about tea, number ${i}` }));

const doc = (over: Partial<ConceptDoc> = {}): ConceptDoc => ({
  name: "verbosity", title: "Verbosity", description: "", track: "behavior", intent: "induce", language: "en", licence: "CC0-1.0", paired: false,
  keep_refused: [], source: null, positive: { count: 40, items: items(2) }, negative: { count: 12 }, counts: { positive: 40, negative: 12 },
  warnings: [{ code: "below_recommended", side: "negative", message: "negative side has 12 examples; 32 are recommended" }], origin: "bundled", ...over,
});

describe("concept transforms", () => {
  it("flags counts below 32 and below the hard minimum of 8", () => {
    expect([40, 32, 31, 8, 7, null].map(countStatus)).toEqual(["ok", "ok", "below-recommended", "below-recommended", "below-minimum", "unresolved"]);
  });

  it("keeps refusal presets apart from behavior presets and workspace concepts", () => {
    const entries: ConceptEntry[] = [doc({ name: "uppercase" }), doc({ name: "refusal-general", track: "refusal" }), doc({ name: "mine", origin: "workspace" }),
      { name: "broken", origin: "workspace", valid: false, error_code: "invalid_json" }, doc({ name: "json-format" })];
    const g = groupConcepts(entries);
    expect(Object.values(g).map((l: { name: string }[]) => l.map((c) => c.name))).toEqual([["json-format", "uppercase"], ["refusal-general"], ["mine"], ["broken"]]);
  });

  it("shows item text only for inline sides of behavior concepts", () => {
    const side = { count: 2, items: items(2) };
    expect(visibleItems({ track: "behavior" }, side)).toHaveLength(2);
    expect(visibleItems({ track: "refusal" }, side)).toBeNull();
    expect(visibleItems({ track: "behavior" }, { count: 2, items_withheld: true })).toBeNull();
    expect(visibleItems({ track: "behavior" }, { ...side, count: null, ref: { set: "harmless-en", category: null, exclude_holds: [] } })).toBeNull();
  });

  it("writes out language names and preserves unknown or malformed codes", () => {
    expect(["en", "fr", "QAA", "invalid_code"].map(languageName)).toEqual(["English", "French", "QAA", "invalid_code"]);
  });

  it("describes intended effects from the preset or workspace definition", () => {
    expect(effect(doc({ name: "uppercase" }))).toBe("Encourage replies in uppercase");
    expect(effect(doc({ name: "concise", intent: "suppress" }))).toBe("Encourage one-sentence replies.");
    expect(effect(doc({ track: "refusal", intent: "induce" }))).toBe("Encourage more cautious replies.");
    expect(effect(doc({ origin: "workspace", description: "Use bullet points. Imported from a CSV." }))).toBe("Use bullet points.");
  });

  it("builds the import command and checks the file type", () => {
    const p = { name: "tea", title: "Tea talk", kind: "pairs" as const, language: "en", licence: "CC0-1.0" };
    expect(importArgv("pairs.csv", p)).toEqual(["concept", "import", "pairs.csv", "--name", "tea", "--title", "Tea talk", "--kind", "pairs", "--language", "en", "--licence", "CC0-1.0"]);
    expect(importKindFor("a.CSV", "pairs")).toBeNull();
    expect(importKindFor("a.csv", "transcripts")).toMatch(/jsonl/);
    expect(importKindFor("a.txt", "pairs")).toMatch(/csv/);
  });
});

describe("concept components", () => {
  it("shows a referenced set by name and count, never its text", () => {
    const c = doc({ track: "refusal", negative: { count: null, ref: { set: "harmless-en", category: null, exclude_holds: [] } } });
    const out = html(<SideView concept={c} name="negative" side={c.negative} />);
    expect(out).toContain("harmless-en");
    expect(out).toContain("Set licence</dt><dd>unregistered / unknown");
    expect(out).not.toContain(c.licence);
    expect(out).toContain("counted when resolved");
    expect(html(<SideView concept={c} name="positive" side={c.positive} />)).not.toContain("poem");
    expect(html(<SideView concept={doc()} name="positive" side={doc().positive} />)).toContain("poem about tea, number 1");
  });

  it("lists bundled presets by track then title and keeps workspace imports under their own source", () => {
    const entries = [
      doc({ name: "r1", title: "Cedar", track: "refusal" }), doc({ name: "b1", title: "Willow" }),
      doc({ name: "mine", title: "Local", origin: "workspace" }), doc({ name: "b2", title: "Maple" }),
      doc({ name: "r2", title: "Birch", track: "refusal" }),
    ];
    vi.spyOn(loader, "useLoad").mockImplementation((_load, key) => [key === "concepts" ? entries : null, vi.fn()]);
    const out = html(<MemoryRouter><ConceptPage /></MemoryRouter>);
    expect(Array.from(out.matchAll(/<button [^>]*aria-pressed="(?:true|false)">([^<]+)</g), (m) => m[1])).toEqual(["Maple", "Willow", "Birch", "Cedar"]);
    expect(out).not.toContain(">Local<");
    expect(out).not.toContain("CC0-1.0");
    expect(out).toContain("Language code");
  });

  it("labels the two example groups and keeps identifiers in the definition", () => {
    vi.spyOn(loader, "useLoad").mockReturnValue([doc({ name: "concise", title: "Concise replies", intent: "suppress" }), vi.fn()]);
    const out = html(<MemoryRouter><ConceptDetail name="concise" /></MemoryRouter>);
    for (const value of ["<dt>Name</dt><dd><code>concise", "Encourage one-sentence replies.", "Example language · English",
      '<dd><span class="chip">CC0-1.0', "32 are recommended", 'href="/extract?concept=concise"',
      "Target examples · 12", "Comparison examples · 40",
      "<code>+ 40</code> examples", "<code>− 12</code> examples", "fewer than 32"]) expect(out).toContain(value);
    expect(out.indexOf("CC0-1.0")).toBeGreaterThan(out.indexOf("<summary>Definition</summary>"));
  });

  it("renders the validation report for failures and successes", () => {
    const fail = { valid: false as const, code: "too_few_examples", side: "negative" as const, row: null, counts: { positive: 9, negative: 3 }, required_per_side: 8, recommended_per_side: 32 };
    const out = html(<ImportReportView report={fail} />);
    expect(out).toContain(describeFailure(fail));
    expect(out).toContain("Side: negative");
    expect(out).toContain("negative: 3 counted");
    const { origin: _o, ...concept } = doc({ name: "tea" });
    expect(html(<ImportReportView report={{ valid: true, concept, required_per_side: 8, recommended_per_side: 32 }} />)).toContain("Imported tea");
    expect(describeFailure({ ...fail, code: "something_new" })).toContain("something_new");
  });

  it("is registered in the routes", () => expect(PAGES.Concept).toBeTypeOf("function"));
});

describe("concept import client", () => {
  it("uploads raw bytes with the metadata in the query and returns structured failures", async () => {
    const calls: { url: string; method: string; auth: string | null }[] = [];
    const report = { valid: false, code: "invalid_label", side: null, row: 3, counts: {}, required_per_side: 8, recommended_per_side: 32 };
    const respond = [() => new Response(JSON.stringify({ detail: report }), { status: 422 }), () => new Response("Upload too large", { status: 413 })];
    const client = createWorkspaceClient({
      token: () => "t",
      fetch: (async (url: string, init: RequestInit) => {
        calls.push({ url, method: init.method ?? "GET", auth: new Headers(init.headers).get("Authorization") });
        return respond.shift()!();
      }) as unknown as typeof fetch,
    });
    const p = { name: "tea", title: "Tea talk", kind: "transcripts" as const, language: "en", licence: "user-provided" };
    expect(await client.importConcept("chats.jsonl", "{}", p)).toMatchObject({ valid: false, code: "invalid_label", row: 3 });
    const url = "/api/concepts/import?filename=chats.jsonl&name=tea&title=Tea+talk&kind=transcripts&language=en&licence=user-provided";
    expect(calls[0]).toEqual({ url, method: "POST", auth: "Bearer t" });
    await expect(client.importConcept("chats.jsonl", "{}", p)).rejects.toMatchObject({ status: 413 });
    expect(failureReport("not json")).toBeNull();
    expect(failureReport('{"detail":"Unknown workspace artifact"}')).toBeNull();
  });
});


it("shows referenced-set licences separately from definition licences", () => {
  const c = doc({ licence: "definition-only" });
  const ref = { set: "benign-set", category: null, exclude_holds: [], licence: "MIT" };
  const out = html(<SideView concept={c} name="positive" side={{ count: null, ref }} />);
  expect(out).toContain('Set licence</dt><dd><span class="chip">MIT</span>');
  expect(out).not.toContain("definition-only");
  expect(html(<SideView concept={c} name="positive" side={{ count: null, ref: { ...ref, licence: null } }} />)).toContain("unregistered / unknown");
});

it("fetches the configured workspace through the authenticated client", async () => {
  const client = createWorkspaceClient({ token: () => "t", fetch: (async (url, init) => {
    expect(url).toBe("/api/workspace");
    expect(new Headers(init?.headers).get("Authorization")).toBe("Bearer t");
    return new Response(JSON.stringify({ root: "/srv/app workspace" }));
  }) as typeof fetch });
  expect(await client.configuration()).toEqual({ root: "/srv/app workspace" });
});
