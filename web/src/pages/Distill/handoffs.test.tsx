import { expect, it } from "vitest";
import { renderPage } from "../handoffFixtures";
import { Distill } from "./Distill";

it.each([true, false])("sets the model when inference enabled is %s", (served) => {
  const markup = renderPage(<Distill />, "/", served);
  expect(markup).toContain("Model <code>base</code>");
  expect(markup).toContain("<summary>Advanced</summary>");
  expect(markup).not.toContain("Workspace folder");
});
