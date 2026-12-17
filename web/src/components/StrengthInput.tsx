export function StrengthInput({ label, value, onChange, range, allowBlank, disabled }: {
  label: string; value: string; onChange(text: string): void; range?: [number, number]; allowBlank?: boolean; disabled?: boolean;
}) {
  const within = range && range.every(Number.isFinite) && range[0] < range[1] && value.trim() !== "" &&
    Number(value) >= range[0] && Number(value) <= range[1];
  return <div className="strength-input">
    <label>{label}<input type="number" step="any" required={!allowBlank} value={value} disabled={disabled} onChange={(e) => onChange(e.target.value)} /></label>
    {within && <input type="range" aria-label={label + " range"} min={range[0]} max={range[1]} step="any"
      value={value} disabled={disabled} onChange={(e) => onChange(e.target.value)} />}
  </div>;
}
