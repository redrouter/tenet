import type { Client } from "../api/client";
import type { JobsAction } from "./reducer";

export const RETRY_BASE_MS = 5000, RETRY_MAX_MS = 60000;

/**
 * Keeps one event stream open per live job. A stream that ends while its job is
 * still live is reopened only after a backoff (base, doubling, capped), so a server
 * or proxy that closes streams early cannot drive a reconnect loop.
 */
export class JobStreams {
  private open = new Map<string, AbortController>();
  private attempts = new Map<string, number>();
  private retry = new Map<string, { at: number; delay: number }>();

  constructor(
    private client: Pick<Client, "streamEvents" | "getJob">,
    private dispatch: (action: JobsAction) => void,
    private now: () => number = Date.now,
  ) {}

  /** Open streams for live ids that are due, and close streams for ids no longer live. */
  sync(live: Iterable<string>, attemptOf: (id: string) => number = () => 1): void {
    const wanted = new Set(live);
    for (const id of wanted) {
      const attempt = attemptOf(id);
      if (this.attempts.get(id) !== attempt) {
        this.open.get(id)?.abort();
        this.open.delete(id);
        this.retry.delete(id);
        this.attempts.set(id, attempt);
      }
    }
    for (const id of this.attempts.keys()) if (!wanted.has(id)) this.attempts.delete(id);
    for (const [id, controller] of this.open) if (!wanted.has(id)) (controller.abort(), this.open.delete(id));
    for (const id of this.retry.keys()) if (!wanted.has(id)) this.retry.delete(id);
    for (const id of wanted) {
      if (this.open.has(id) || (this.retry.get(id)?.at ?? 0) > this.now()) continue;
      this.start(id);
    }
  }

  close(): void {
    this.open.forEach((controller) => controller.abort());
    this.open.clear();
  }

  private start(id: string): void {
    const controller = new AbortController();
    this.open.set(id, controller);
    let heard = false, done = false;
    const onEvent: Parameters<Client["streamEvents"]>[1] = (event) => {
      if (controller.signal.aborted) return;
      heard = true;
      this.dispatch({ type: "event", id, event });
    };
    const ended = () => {
      if (done || controller.signal.aborted) return;
      done = true;
      const prev = heard ? 0 : this.retry.get(id)?.delay ?? 0;
      const delay = Math.min(RETRY_MAX_MS, prev ? prev * 2 : RETRY_BASE_MS);
      this.retry.set(id, { at: this.now() + delay, delay });
    };
    this.client
      .streamEvents(id, onEvent, controller.signal)
      .then(() => (ended(), this.client.getJob(id))) // the final state comes from the server
      .then((job) => controller.signal.aborted || this.dispatch({ type: "upsert", job }))
      .catch((err: unknown) => {
        if (controller.signal.aborted) return;
        ended();
        this.dispatch({ type: "error", message: err instanceof Error ? err.message : String(err) });
      })
      .finally(() => this.open.get(id) === controller && this.open.delete(id));
  }
}
