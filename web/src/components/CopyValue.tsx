import { useId, useLayoutEffect, useRef, useState } from "react";
import { copyText, type CopyStatus } from "./CopyCommand";

export function CopyValue({ name, value, standalone }: { name: string; value: string; standalone?: boolean }) {
  if (standalone) return <div className="copy-value"><span>{name}</span><code>{value}</code></div>;
  return <Identifier key={value} name={name} value={value} />;
}

function Identifier({ name, value }: { name: string; value: string }) {
  const [result, setResult] = useState<{ status: CopyStatus }>();
  const details = useRef<HTMLDetailsElement>(null);
  const field = useRef<HTMLTextAreaElement>(null);
  const labelId = useId();
  const status = result?.status;
  useLayoutEffect(() => {
    if (result?.status === "failed" && details.current && field.current) {
      details.current.open = true;
      field.current.focus();
      field.current.select();
    }
  }, [result]);

  return <div className="copy-value">
    <span id={labelId}>{name}</span>
    <button type="button" aria-label={`Copy ${name}`} onClick={async () => {
      setResult({ status: await copyText(value, navigator.clipboard) });
    }}>Copy</button>
    <span role="status">{status === "copied" ? "Copied" : status === "failed" ? "Copy failed. Copy the selected value manually." : ""}</span>
    <details ref={details}>
      <summary>Full value</summary>
      {status === "failed"
        ? <textarea ref={field} className="mono" aria-labelledby={labelId} value={value} readOnly rows={2} />
        : <code>{value}</code>}
    </details>
  </div>;
}
