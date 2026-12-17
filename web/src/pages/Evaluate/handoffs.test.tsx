import { expect, it } from "vitest";
import { renderPage } from "../handoffFixtures";
import { EvaluatePage } from "./EvaluatePage";

it.each([true, false])("sets the model when inference enabled is %s", (served) => {
  const markup = renderPage(<EvaluatePage />, "/", served);
  expect(markup).toContain(`value="base" selected`);
  expect(markup).toContain("<summary>Advanced</summary>");
  expect(markup).not.toMatch(/Bench endpoint|Locked test|Workspace folder/);
});

const render = (digest: string) => renderPage(<EvaluatePage />, `/evaluate?file=linked.tenet.safetensors&digest=${digest}`);
it("uses the linked file, its bound model and the configured workspace", () => {
  const markup = render("linked");
  expect(markup).toContain('value="linked.tenet.safetensors" selected');
  expect(markup).toContain('value="base" selected');
  expect(markup).toContain("/sample/files/linked.tenet.safetensors");
});

it("asks for a file when its recorded digest no longer matches", () => {
  const markup = render("old");
  expect(markup).toContain("Choose a file from this workspace.");
  expect(markup).not.toContain("/sample/files/linked.tenet.safetensors");
  expect(markup).not.toContain("/sample/files/first.tenet.safetensors");
});
