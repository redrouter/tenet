import { describe, expect, it } from "vitest";
import type { Job } from "../api/types";
import type { JobsAction } from "./reducer";
import { JobStreams, RETRY_BASE_MS, RETRY_MAX_MS } from "./streams";

const live = { id: "j1", finished: null } as unknown as Job;
const flush = async () => {
  for (let i = 0; i < 10; i++) await Promise.resolve();
};

/** A client whose streams end at once (or fail) while the job stays live, like an early-closing proxy. */
function setup(fail = false) {
  const calls = { stream: 0, get: 0 };
  const actions: JobsAction[] = [];
  let t = 0;
  const client = {
    streamEvents: async () => {
      calls.stream++;
      if (fail) throw new Error("reset");
      return 0;
    },
    getJob: async () => (calls.get++, live),
  };
  const streams = new JobStreams(client, (a) => actions.push(a), () => t);
  return { calls, actions, streams, tick: (ms: number) => void (t += ms) };
}

describe("JobStreams", () => {
  it("does not reconnect in a loop when the stream ends while the job is live", async () => {
    const { calls, actions, streams, tick } = setup();
    // Re-sync after every microtask flush, as the provider re-renders after each upsert.
    for (let i = 0; i < 50; i++) (streams.sync(["j1"]), await flush());
    expect(calls.stream).toBe(1);
    expect(actions).toEqual([{ type: "upsert", job: live }]);
    tick(RETRY_BASE_MS - 1);
    streams.sync(["j1"]);
    expect(calls.stream).toBe(1);
    tick(1);
    streams.sync(["j1"]);
    await flush();
    expect(calls.stream).toBe(2);
    // The next wait doubles.
    tick(RETRY_BASE_MS);
    streams.sync(["j1"]);
    expect(calls.stream).toBe(2);
    tick(RETRY_BASE_MS);
    streams.sync(["j1"]);
    expect(calls.stream).toBe(3);
  });

  it("backs off after errors too, up to the cap, and forgets ids that are no longer live", async () => {
    const { calls, actions, streams, tick } = setup(true);
    for (let i = 0; i < 12; i++) (streams.sync(["j1"]), await flush(), tick(RETRY_MAX_MS));
    expect(calls.stream).toBe(12);
    expect(actions.filter((a) => a.type === "error")).toHaveLength(12);
    streams.sync([]);
    streams.sync(["j1"]);
    expect(calls.stream).toBe(13);
  });

  it("aborts streams for jobs that finished, and on close", async () => {
    let signal: AbortSignal | undefined;
    const client = {
      streamEvents: (_id: string, _on: unknown, s?: AbortSignal) => ((signal = s), new Promise<number>(() => {})),
      getJob: async () => live,
    };
    const actions: JobsAction[] = [];
    const streams = new JobStreams(client, (a) => actions.push(a));
    streams.sync(["j1"]);
    streams.sync([]);
    expect(signal?.aborted).toBe(true);
    streams.sync(["j1"]);
    streams.close();
    expect(signal?.aborted).toBe(true);
    await flush();
    expect(actions).toEqual([]);
  });
});
