import { Link } from "react-router";

export function InspectionChanged({ file, onRecover }: { file: string | undefined; onRecover?: () => void }) {
  return <p className="error" role="alert">
    This file changed since inspection. Inspect the current file to continue.
    {file && <> <Link to={"/inspect?" + new URLSearchParams({ file })} onClick={(event) => {
      if (event.button === 0 && !event.metaKey && !event.altKey && !event.ctrlKey && !event.shiftKey) onRecover?.();
    }}>Inspect current file</Link></>}
  </p>;
}
