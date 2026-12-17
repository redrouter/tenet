import { createContext } from "react";
import { api, ApiError, readToken } from "./client";
import { useLoad } from "../pages/Concept/useLoad";
import type { Health } from "./types";

type HealthResult =
  | { kind: "connected"; health: Health }
  | { kind: "failed"; status: number | null; hadToken: boolean };

async function checkHealth(): Promise<HealthResult> {
  const hadToken = !!readToken();
  try {
    const health = await api.health();
    if (health.ok) return { kind: "connected", health };
    return { kind: "failed", status: null, hadToken };
  } catch (error) {
    return { kind: "failed", status: error instanceof ApiError ? error.status : null, hadToken };
  }
}

export function useHealth() {
  const [result, refresh] = useLoad(checkHealth, "health");
  const health: HealthResult | null = typeof result === "string"
    ? { kind: "failed", status: null, hadToken: false } : result;
  return { health, refresh };
}

export const HealthContext = createContext<{ health: HealthResult | null; refresh: () => void }>({
  health: null, refresh: () => {},
});
