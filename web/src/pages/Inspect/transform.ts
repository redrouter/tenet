// Pure transforms from `tenet inspect --json` data to chart props. No values are computed
// beyond selecting, reshaping and labelling what the command returned.
import type {
  CausalLayer,
  InspectOverlay,
  InspectResult,
  InspectRun,
  NullSummary,
  ReportProvenance,
  SeriesProvenance,
} from "../../api/inspect";
import type { BandPoint, LineSeries } from "../../charts/LineChart";
import { seriesColor } from "../../charts/scale";
import type { ProvenanceProps } from "../../components/Provenance";
import { shortName } from "./Identifier";

const hash = (h: string) => (/^[0-9a-f]{16,}$/.test(h) ? `sha256 ${h}` : h);

export const seriesProvenance = (p: SeriesProvenance): ProvenanceProps => ({
  promptSet: hash(p.prompt_set_hash),
  tokenPosition: p.token_position,
  hookSite: p.hook_site,
  layerNumbering: p.layer_numbering,
  n: p.n,
});

export const klProvenance = (p: SeriesProvenance): ProvenanceProps => ({
  ...seriesProvenance(p),
  promptSet: p.harmless_prompt_set_hash ? hash(p.harmless_prompt_set_hash) : null,
  n: p.n_harmless ?? null,
});

export const reportProvenance = (p: ReportProvenance): ProvenanceProps => ({
  promptSet: hash(p.prompt_set),
  tokenPosition: p.token_position,
  hookSite: p.hook_site,
  layerNumbering: p.layer_numbering,
  n: p.n_pos + p.n_neg,
});

export const runLabel = (run: InspectRun, i: number) => `run ${i + 1} · ${run.source.slice(0, 8)}`;

const nums = (v: unknown): (number | null)[] =>
  Array.isArray(v) ? v.map((x) => (typeof x === "number" ? x : null)) : [];

export const layerPoints = (layers: number[], values: unknown) => {
  const ys = nums(values);
  return layers.map((x, i) => ({ x, y: ys[i] ?? null }));
};

/** A null summary's percentile band as a dashed series centred on its mean; null when inapplicable. */
export function nullSeries(
  id: string,
  label: string,
  layers: number[],
  s: NullSummary | undefined,
  pick: (v: unknown) => unknown = (v) => v,
): LineSeries | null {
  if (!s || !s.applicable) return null;
  const lo = nums(pick(s.low)),
    hi = nums(pick(s.high));
  const band: BandPoint[] = layers.flatMap((x, i) =>
    lo[i] != null && hi[i] != null ? [{ x, lo: lo[i]!, hi: hi[i]! }] : [],
  );
  return { id, label, color: "var(--muted)", isNull: true, points: layerPoints(layers, pick(s.mean)), band };
}

export type Metric = "auroc" | "probe_accuracy" | "relative_norm";

/** A per-layer metric from the layer report, with random-direction and shuffled-label nulls where they apply. */
export function metricSeries(result: InspectResult, metric: Metric): { series: LineSeries[]; inapplicable: string[] } {
  const series: LineSeries[] = [];
  const inapplicable: string[] = [];
  result.runs.forEach((run, i) => {
    const r = run.metrics;
    series.push({
      id: `${i}`,
      label: runLabel(run, i),
      color: seriesColor(i),
      points: layerPoints(run.layers, r.metrics[metric]),
    });
    for (const [kind, name] of [
      ["random_direction", "random direction"],
      ["shuffled_labels", "shuffled labels"],
    ] as const) {
      const s = r.nulls[kind][metric];
      const ns = nullSeries(`${i}-${kind}`, `run ${i + 1} null: ${name}`, run.layers, s);
      if (ns) series.push(ns);
      else if (s && !s.applicable && i === 0) inapplicable.push(`${name} null not drawn: ${s.reason}`);
    }
  });
  return { series, inapplicable };
}

export type CausalKey = "final_projection_shift_proxy" | "first_token_kl_nats" | "refusal_opening_mass_shift_proxy";

const causalValues = (values: CausalLayer[], key: CausalKey) => values.map((v) => v[key] ?? null);

/** Per-layer causal effect or drift, with the random-direction null and (for the projection) the shuffled-label refit. */
export function causalSeries(result: InspectResult, key: CausalKey): LineSeries[] {
  return result.runs.flatMap((run, i) => {
    const out: LineSeries[] = [
      {
        id: `${i}`,
        label: runLabel(run, i),
        color: seriesColor(i),
        points: layerPoints(run.layers, causalValues(run.causal.values, key)),
      },
      {
        id: `${i}-random`,
        label: `run ${i + 1} null: random direction`,
        color: "var(--muted)",
        isNull: true,
        points: layerPoints(run.layers, causalValues(run.causal.nulls.random_direction.values, key)),
      },
    ];
    const sh = run.causal.nulls.shuffled_labels;
    if (sh.applicable && Array.isArray(sh[key]))
      out.push({
        id: `${i}-shuffled`,
        label: `run ${i + 1} null: shuffled labels`,
        color: "var(--muted)",
        isNull: true,
        points: layerPoints(run.layers, sh[key]),
      });
    return out;
  });
}

export const hasRefusalMass = (result: InspectResult) =>
  result.runs.some((r) => r.causal.values.some((v) => typeof v.refusal_opening_mass_shift_proxy === "number"));

/** Missing measurements stay explicit even when the edit applied at that position. */
export function unmeasuredLayers(run: InspectRun, key: CausalKey): string[] {
  return run.layers.flatMap((l, i) => {
    const v = run.causal.values[i];
    if (v?.applied_at_measured_position && v[key] != null) return [];
    const reason = v?.reason ?? (v?.applied_at_measured_position === false ? "edit did not apply" : "");
    return [`Layer ${l}: Unmeasured${reason ? ` (${reason})` : ""}`];
  });
}

/** Cosine to each reference direction, with each reference's random-direction band. */
export function referenceSeries(result: InspectResult): LineSeries[] {
  return result.runs.flatMap((run, i) =>
    run.metrics.reference_names.flatMap((name, r) => {
      const col = (m: unknown) => (Array.isArray(m) ? m.map((row) => (Array.isArray(row) ? row[r] : null)) : []);
      const measured: LineSeries = {
        id: `${i}-${r}`,
        label: `${runLabel(run, i)} vs ${shortName(name)}`,
        color: seriesColor((i + r) % 3),
        points: layerPoints(run.layers, col(run.metrics.metrics.reference_cosine)),
      };
      const ns = nullSeries(
        `${i}-${r}-null`,
        `run ${i + 1} null vs ${shortName(name)}: random direction`,
        run.layers,
        run.metrics.nulls.random_direction.reference_cosine,
        col,
      );
      return ns ? [measured, ns] : [measured];
    }),
  );
}

/** The 95% analytic random-direction band for an overlay pair (mean ± 1.96 standard deviations, as the command reports). */
export function overlaySeries(result: InspectResult): LineSeries[] {
  return result.overlays.flatMap((o: InspectOverlay, k) => {
    const [a, b] = o.runs;
    const { mean, standard_deviation: sd } = o.nulls.random_direction;
    return [
      {
        id: `o${k}`,
        label: `run ${a + 1} vs run ${b + 1}`,
        color: seriesColor(k),
        points: layerPoints(o.layers, o.cosine),
      },
      {
        id: `o${k}-null`,
        label: `null: random direction (${o.nulls.random_direction.kind}, ±1.96 sd)`,
        color: "var(--muted)",
        isNull: true,
        points: o.layers.map((x) => ({ x, y: mean })),
        band: o.layers.map((x) => ({ x, lo: mean - 1.96 * sd, hi: mean + 1.96 * sd })),
      },
    ];
  });
}

/** Readout for a heatmap cell: the random-direction 2.5-97.5 percentile band at that cell. */
export function cosineCellNote(run: InspectRun) {
  const s = run.metrics.nulls.random_direction.layer_cosine;
  return (r: number, c: number) => {
    if (!s || !s.applicable) return null;
    const lo = (s.low as number[][])[r]?.[c],
      hi = (s.high as number[][])[r]?.[c];
    return lo == null || hi == null ? null : `random-direction null band [${lo.toFixed(3)}, ${hi.toFixed(3)}]`;
  };
}

/** Logit-lens promoted/suppressed tokens at one layer, with the random direction's extreme logits as the null. */
export function lensAt(run: InspectRun, layer: number) {
  const i = run.layers.indexOf(layer);
  const v = run.lens.values[i];
  if (i < 0 || !v) return null;
  const n = run.lens.nulls.random_direction.values[i];
  return {
    promoted: v.promoted.map((t) => ({ label: t.token, value: t.logit })),
    suppressed: v.suppressed.map((t) => ({ label: t.token, value: t.logit })),
    nullPromoted: n?.promoted[0]?.logit ?? null,
    nullSuppressed: n?.suppressed[0]?.logit ?? null,
  };
}
