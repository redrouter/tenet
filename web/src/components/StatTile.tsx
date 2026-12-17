import type { ReactNode } from "react";

type Props = { label: ReactNode; value: ReactNode; unit?: string | undefined; detail?: string | undefined };

export function StatTile({ label, value, unit, detail }: Props) {
  return <dl className="stat-tile">
    <dt>{label}</dt>
    <dd className="stat-value">{value}{unit && ` ${unit}`}</dd>
    {detail && <dd className="stat-detail">{detail}</dd>}
  </dl>;
}
