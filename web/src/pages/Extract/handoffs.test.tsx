import { expect, it } from "vitest";
import { renderPage } from "../handoffFixtures";
import { ExtractPage } from "./ExtractPage";
import { RecoverTab } from "./RecoverTab";

it.each([true, false])("sets the model when inference enabled is %s", (served) => {
  const markup = renderPage(<ExtractPage />, "/", served);
  expect(markup).toContain(`value="${served ? "served" : "first"}" selected`);
  expect(markup).toMatch(/Behavior.*Base model.*Output filename.*<summary>Method settings<\/summary>.*Seed.*Overwrite output.*<\/details>.*Create steering file/s);
});

it("keeps recovery settings between the output file and the action", () => {
  const markup = renderPage(<RecoverTab jobId={null} setJobId={() => {}} onVerified={() => {}} />);
  expect(markup).toContain("Choose two model snapshot folders on this server.");
  expect(markup).toMatch(/Output file.*<details><summary>Advanced<\/summary>.*Maximum rank.*<\/details>.*type="submit"/s);
});

it("verifies the linked base revision", () => {
  for (const revision of ["fixture", "stale"]) {
    const out = renderPage(<ExtractPage />, `/extract?model=base&revision=${revision}`, true);
    expect(out.includes('value="base" selected')).toBe(revision === "fixture");
    expect(out).toContain('value="" selected="">Choose a behavior');
  }
});
