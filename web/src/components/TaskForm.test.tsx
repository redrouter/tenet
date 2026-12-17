// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, test, vi } from "vitest";
import { TaskForm } from "./TaskForm";

afterEach(cleanup);

function setup(busy = false) {
  const onSubmit = vi.fn();
  render(
    <TaskForm label="Example task" onSubmit={onSubmit} busy={busy}>
      <label>Prompt<textarea defaultValue="Name three colours." /></label>
      <label>Name<input required defaultValue="" /></label>
      <button type="submit">Run</button>
    </TaskForm>,
  );
  return onSubmit;
}

test("Cmd/Ctrl+Enter submits from a textarea; plain Enter does not", async () => {
  const onSubmit = setup();
  const user = userEvent.setup();
  await user.type(screen.getByRole("textbox", { name: "Name" }), "colours");
  await user.click(screen.getByRole("textbox", { name: "Prompt" }));
  await user.keyboard("{Enter}");
  expect(onSubmit).not.toHaveBeenCalled();
  await user.keyboard("{Control>}{Enter}{/Control}");
  expect(onSubmit).toHaveBeenCalledTimes(1);
  await user.keyboard("{Meta>}{Enter}{/Meta}");
  expect(onSubmit).toHaveBeenCalledTimes(2);
});

test("an invalid form shows no error until submit, then focuses the first invalid field", async () => {
  const onSubmit = setup();
  expect(screen.queryByRole("alert")).toBeNull();
  await userEvent.setup().click(screen.getByRole("button", { name: "Run" }));
  expect(onSubmit).not.toHaveBeenCalled();
  const name = screen.getByRole("textbox", { name: "Name" });
  expect(name.getAttribute("aria-invalid")).toBe("true");
  expect(document.activeElement).toBe(name);
});

test("a busy form ignores the shortcut", async () => {
  const onSubmit = setup(true);
  const user = userEvent.setup();
  await user.click(screen.getByRole("textbox", { name: "Prompt" }));
  await user.keyboard("{Control>}{Enter}{/Control}");
  expect(onSubmit).not.toHaveBeenCalled();
});
