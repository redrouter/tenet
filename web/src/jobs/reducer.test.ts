import { describe, expect, it } from "vitest";
import type { Job } from "../api/types";
import { LOG_LINES_KEPT, initialJobsState, jobsInOrder, jobsReducer as reduce, type JobsState } from "./reducer";

const make = (id: string, over: Partial<Job> = {}): Job => ({
  id, label: null, argv: ["inspect", "f"], command: "inspect", state: "queued",
  created: 0, started: null, finished: null, exit_code: null, progress: null, ...over,
});
const loaded = (jobs: Job[], s: JobsState = initialJobsState) => reduce(s, { type: "loaded", jobs });

describe("jobsReducer", () => {
  it("loads in server order, clears errors, and keeps jobs that fall off a later page", () => {
    let s = loaded([make("b"), make("a")], reduce(initialJobsState, { type: "error", message: "down" }));
    expect(jobsInOrder(s).map((j) => j.id)).toEqual(["b", "a"]);
    expect(s.error).toBeNull();
    s = loaded([make("c")], s);
    expect(s.order).toEqual(["c", "b", "a"]);
  });

  it("knows when the list has loaded, and ignores a stale poll that predates a job finishing", () => {
    expect(initialJobsState.loaded).toBe(false);
    expect(loaded([]).loaded).toBe(true);
    let s = reduce(loaded([make("a")]), { type: "upsert", job: make("a", { state: "done", finished: 9, exit_code: 0 }) });
    s = loaded([make("a", { state: "running", started: 1 }), make("b")], s);
    expect(s.byId.a).toMatchObject({ state: "done", finished: 9 });
    expect(s.order).toEqual(["a", "b"]);
  });

  it("prepends a new job on upsert and replaces a known one in place", () => {
    let s = reduce(loaded([make("a")]), { type: "upsert", job: make("b") });
    s = reduce(s, { type: "upsert", job: make("a", { state: "cancelled", finished: 5 }) });
    expect(s.order).toEqual(["b", "a"]);
    expect(s.byId.a?.state).toBe("cancelled");
  });

  it("applies state, progress and embedded-job events", () => {
    const ev = (s: JobsState, event: Record<string, unknown>) =>
      reduce(s, { type: "event", id: "a", event: event as never });
    let s = ev(loaded([make("a")]), { type: "state", state: "running" });
    s = ev(s, { type: "progress", step: 2, total: 8, message: "capture" });
    expect(s.byId.a).toMatchObject({ state: "running", progress: { step: 2, total: 8, message: "capture" } });
    s = ev(s, { type: "progress", progress: { step: 3 } });
    expect(s.byId.a?.progress).toEqual({ step: 3, total: null, message: null });
    expect(ev(s, { type: "progress", step: "x" })).toEqual(s);
    s = ev(s, { type: "state", job: make("a", { state: "failed", finished: 9, exit_code: 2 }) });
    expect(s.byId.a).toMatchObject({ state: "failed", finished: 9, exit_code: 2 });
  });

  it("ignores state events for unknown jobs", () => {
    const s = loaded([make("a")]);
    expect(reduce(s, { type: "event", id: "zz", event: { type: "state", state: "running" } })).toBe(s);
  });

  it("caps the log tail and keeps unrecognised log events as JSON", () => {
    let s = loaded([make("a")]);
    for (let i = 0; i < LOG_LINES_KEPT + 3; i++) s = reduce(s, { type: "event", id: "a", event: { type: "log", line: `l${i}` } });
    s = reduce(s, { type: "event", id: "a", event: { type: "log", other: 1 } });
    expect(s.logs.a).toHaveLength(LOG_LINES_KEPT);
    expect(s.logs.a?.slice(-2)).toEqual([`l${LOG_LINES_KEPT + 2}`, '{"other":1}']);
  });

  it("starts a fresh log on requeue and ignores a late poll of the earlier attempt", () => {
    const first = make("a", { state: "failed", finished: 5 });
    const retry = make("a", { attempt: 2 });
    const failed = reduce(loaded([first]), { type: "event", id: "a", event: { type: "log", line: "old" } });
    for (const s of [loaded([retry], failed), reduce(failed, { type: "upsert", job: retry })]) {
      expect(s.logs.a).toBeUndefined();
      expect(loaded([first], s).byId.a).toEqual(retry);
    }
  });
});
