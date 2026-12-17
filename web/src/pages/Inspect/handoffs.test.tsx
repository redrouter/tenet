import { expect, it } from "vitest";
import { renderPage } from "../handoffFixtures";
import { Inspect } from "./index";

it.each([true, false])("sets the model when inference enabled is %s", (served) => {
  const markup = renderPage(<Inspect />, "/", served);
  expect(markup).toContain('class="meta-chip">Base model base</span>');
  expect(markup).toContain("<summary>Advanced</summary>");
  expect(markup).not.toContain("Workspace folder");
});
