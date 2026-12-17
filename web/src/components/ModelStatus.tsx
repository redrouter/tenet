import { Link } from "react-router";
import type { InferenceInfo } from "../api/inference";
import { Chip } from "./Chip";
import { StatusBadge } from "./StatusBadge";

function deviceLabel(device: string) {
  switch (device.split(":")[0]) {
    case "mps": return "Apple GPU";
    case "cuda": return "NVIDIA GPU";
    case "cpu": return "CPU";
    default: return device;
  }
}

export function ModelStatus({ info, settingsPath }: { info: InferenceInfo | string | null; settingsPath: string }) {
  const available = info && typeof info !== "string" ? info : null;
  const count = available?.files.length ?? 0;
  return <div className="model-status">
    <div className="model-status-details" role="status" aria-label="Chat model status">
      {info === null ? <StatusBadge label="Checking chat model…" tone="neutral" />
        : !available ? <StatusBadge label="Unavailable" tone="error" />
        : available.enabled ? <StatusBadge label="Ready" tone="success" />
        : <StatusBadge label="No chat model" tone="neutral" />}
      {available?.model && <Chip>{available.model}</Chip>}
      {available?.device && <Chip>{deviceLabel(available.device)}</Chip>}
      {available && <Chip>{count} steering {count === 1 ? "variant" : "variants"}</Chip>}
    </div>
    <Link to={settingsPath}>Model settings</Link>
  </div>;
}
