import { formatDeviceMemory, getDevices } from "../api/devices";
import { useLoad } from "../pages/Concept/useLoad";

const canonical = (id: string) => id === "cuda" || id === "mps" ? `${id}:0` : id;

interface Props {
  value: string;
  onChange: (device: string) => void;
  chatDevice: string | null;
}

export function DeviceSelect({ value, onChange, chatDevice }: Props) {
  const [result] = useLoad(getDevices, "devices");
  const inventory = typeof result === "string" ? null : result;
  const resolved = value === "auto" ? inventory?.auto : value;
  return <>
    <label className="form-row">Device
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        <option value="auto">{inventory ? `auto (${inventory.auto})` : "auto"}</option>
        {inventory?.devices.map((device) => {
          const { memory, inUse } = formatDeviceMemory(device);
          const parts = [device.id, device.name, memory, device.type === "mps" && inUse];
          return <option key={device.id} value={device.id}>{parts.filter(Boolean).join(" · ")}</option>;
        })}
        {result === undefined && ["cuda", "mps", "cpu"].map((id) => <option key={id} value={id}>{id}</option>)}
      </select>
    </label>
    {chatDevice && resolved && canonical(chatDevice) === canonical(resolved) &&
      <p className="muted">The chat model is also loaded on this device.</p>}
  </>;
}
