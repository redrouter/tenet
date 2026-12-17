import { createContext, useContext } from "react";
import type { InferenceInfo } from "./inference";

export const InferenceStatusContext = createContext<{
  info: InferenceInfo | string | null;
  refresh: () => void;
} | null>(null);

export function useInferenceStatus() {
  const status = useContext(InferenceStatusContext);
  if (!status) throw new Error("useInferenceStatus requires an InferenceStatusContext provider");
  return status;
}
