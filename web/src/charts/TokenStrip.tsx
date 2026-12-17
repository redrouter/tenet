import { showToken } from "./BarPairs";
import { type ChartProvenance, Frame } from "./Frame";

export interface TokenValue { token: string; value: number | null }

export interface TokenStripProps {
  title: string;
  tokens: TokenValue[];
  unit: string;
  provenance: ChartProvenance;
  /** The same quantity for a null baseline (e.g. a random direction), one value per token. */
  nullValues?: (number | null)[] | null;
  nullLabel?: string;
  note?: string | null | undefined;
}

export function TokenStrip({ title, tokens, unit, provenance, nullValues = null, nullLabel = "random direction", note }: TokenStripProps) {
  return (
    <Frame
      title={title}
      description={`${tokens.length} prompt tokens in order.`}
      provenance={provenance}
      note={note}
      table={{
        columns: ["Index", "Token", unit, `${nullLabel} (${unit})`],
        rows: tokens.map((t, i) => [i + 1, showToken(t.token), t.value, nullValues?.[i] ?? null]),
      }}
    />
  );
}
