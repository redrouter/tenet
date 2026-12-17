import { useLayoutEffect, useRef, useState, type ReactNode } from "react";
import { workspaceApi, type InputEntry } from "../../api/workspace";
import { useLoad } from "../Concept/useLoad";

// Give shared pickers native validity so TaskForm can focus and describe the active control.
export function RequiredChoice({ children, message }: { children: ReactNode; message: string }) {
  const ref = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const fields = ref.current?.querySelectorAll<HTMLInputElement | HTMLSelectElement>("select,input");
    fields?.forEach((field, i) => field.setCustomValidity(i === fields.length - 1 ? message : ""));
  });
  return <div ref={ref}>{children}</div>;
}

export function useInputs() {
  const [data, reload] = useLoad(workspaceApi.inputs, "inputs");
  const [saved, setSaved] = useState<InputEntry[]>([]);
  const entries = [...(Array.isArray(data) ? data.filter((e) => !saved.some((v) => v.value === e.value)) : []), ...saved];
  const onUploaded = (entry: InputEntry) => setSaved((old) => [...old.filter((e) => e.value !== entry.value), entry]);
  return { entries, reload, onUploaded, loading: data === null,
    error: typeof data === "string" ? data : data === undefined ? "Input catalog unavailable." : "" };
}
