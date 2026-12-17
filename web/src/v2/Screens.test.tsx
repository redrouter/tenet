// @vitest-environment jsdom
import { cleanup, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, expect, it, vi } from "vitest";
import { finished } from "../pages/Evaluate/laneFixture";
import { Activity } from "./Activity";
import { ComputePage } from "./Compute";
import { apple, off, open, processor, small } from "./fixture";

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

it("uses FP32 for CPU fit and memory on a GPU machine", async () => {
  open(<ComputePage />, "/compute", { ...off, models: [small], devices: { auto: "mps", devices: [apple, { ...processor, total_bytes: 4e9 }] } });
  await screen.findByText(/needs about 3 GB/);
  await userEvent.setup().selectOptions(screen.getByRole("combobox"), "cpu");
  screen.getByText(/needs about 6 GB/);
  screen.getByText(/Probably too large for CPU/);
  expect(screen.queryByText("Recommended here")).toBeNull();
});

it("keeps older live jobs cancellable alongside the latest 30 finished jobs", async () => {
  const history = Array.from({ length: 31 }, (_, i) => ({ ...finished, id: String(i), created: 40 - i }));
  const live = ["queued", "running"].map(state => ({ ...finished, id: state, state, finished: null }));
  open(<Activity onClose={() => {}} />, "/", off, { "/api/jobs?limit=100": { jobs: [...history, ...live] } });
  expect(await screen.findAllByRole("button", { name: "Cancel" })).toHaveLength(2);
  expect(screen.getAllByRole("listitem")).toHaveLength(32);
});
