import { expect, it } from "vitest";
import { renderPage } from "../handoffFixtures";
import { TunePage } from "./TunePage";

const render = (digest: string) => renderPage(<TunePage />, `/tune?file=linked.tenet.safetensors&digest=${digest}`);
it("reads the verified linked file before showing sweep settings", () => {
  const markup = render("linked");
  expect(markup).toContain('value="linked.tenet.safetensors" selected');
  expect(markup).toContain("Reading steering file…");
  expect(markup).not.toContain("Default target");
});

it("asks for a file when its recorded digest no longer matches", () => {
  const markup = render("old");
  expect(markup).toContain("Choose a file from this workspace.");
  expect(markup).not.toContain("/sample/files/linked.tenet.safetensors");
  expect(markup).not.toContain("/sample/files/first.tenet.safetensors");
});

it("shows the stale inspection message without a link when the file is missing", () => {
  const markup = renderPage(<TunePage />, "/tune?file=missing.tenet.safetensors&digest=old&inspection=inspect-run");
  expect(markup).toContain("This file changed since inspection. Inspect the current file to continue.");
  expect(markup).not.toContain("Inspect current file</a>");
});
