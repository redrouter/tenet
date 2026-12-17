export type StatusTone = "neutral" | "success" | "warning" | "error";

export function StatusBadge({ label, tone }: { label: string; tone: StatusTone }) {
  return <span className="status-badge" data-tone={tone}>{label}</span>;
}
