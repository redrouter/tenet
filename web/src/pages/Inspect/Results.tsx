import { DocsLink } from "../../components/DocsLink";
import { useState, type ReactNode } from "react";
import type { InspectResult } from "../../api/inspect";
import { BarPairs, Heatmap, LineChart, TokenStrip, seriesColor } from "../../charts";
import { Chip } from "../../components/Chip";
import type { ProvenanceProps } from "../../components/Provenance";
import { Identifier, shortName } from "./Identifier";
import {
  causalSeries,
  cosineCellNote,
  hasRefusalMass,
  klProvenance,
  lensAt,
  metricSeries,
  overlaySeries,
  referenceSeries,
  reportProvenance,
  runLabel,
  seriesProvenance,
  unmeasuredLayers,
  type CausalKey,
  type Metric,
} from "./transform";

const HEADLINE = [
  { key: "final_projection_shift_proxy", title: "How strongly each layer responds", unit: "Projection shift" },
  { key: "first_token_kl_nats", title: "Change from the base model on harmless prompts", unit: "First-token KL (nats)" },
] satisfies { key: CausalKey; title: string; unit: string }[];

function compactProvenance(p: ProvenanceProps) {
  const hashPrefix = "sha256 ";
  const promptSet = p.promptSet?.startsWith(hashPrefix)
    ? hashPrefix + shortName(p.promptSet.slice(hashPrefix.length))
    : p.promptSet && shortName(p.promptSet);
  return { ...p, promptSet };
}

const METRICS: { metric: Metric; title: string; y: string; ref?: { y: number; label: string } }[] = [
  {
    metric: "auroc",
    title: "Separation per layer (AUROC of the projection)",
    y: "AUROC",
    ref: { y: 0.5, label: "chance 0.5" },
  },
  {
    metric: "probe_accuracy",
    title: "Linear probe accuracy per layer (held-out)",
    y: "accuracy",
    ref: { y: 0.5, label: "chance 0.5" },
  },
  {
    metric: "relative_norm",
    title: "Direction norm per layer (relative to median residual norm)",
    y: "norm / median residual norm",
  },
];

/** Every chart the inspect result supports, in display order. */
export function Results({ result, heading, nextAction }: { result: InspectResult; heading: string; nextAction?: ReactNode }) {
  const { runs } = result;
  const [layer, setLayer] = useState(result.layers.at(-1) ?? 0);
  const causalProv = runs.map((r) => compactProvenance(seriesProvenance(r.causal.provenance)));
  const klProv = runs.map((r) => compactProvenance(klProvenance(r.causal.provenance)));
  const metricProv = runs.map((r) => compactProvenance(reportProvenance(r.metrics.provenance)));
  const promptSets = new Set([
    ...runs.flatMap((r) => [r.metrics.provenance.prompt_set, r.causal.provenance.prompt_set_hash,
      r.lens.provenance.prompt_set_hash, r.live?.provenance.prompt_set_hash]),
    ...result.overlays.map((o) => o.provenance.prompt_set_hash),
  ]);
  const refs = referenceSeries(result);
  const headline = HEADLINE.map((chart) => ({ ...chart, series: causalSeries(result, chart.key) }));
  return (
    <section className="section">
      <h2>{heading} <DocsLink topic="inspection" /></h2>
      <div className="actions"><Chip>Base model {shortName(result.model.repo.split("/").at(-1) ?? result.model.repo)}</Chip></div>
      <p>First-token KL uses a separate sample of harmless prompts. Use Evaluate to check full replies.</p>
      <div className="inspect-headline">
        {headline.map(({ key, title, unit, series }) => (
          <LineChart key={key} title={title} xLabel="Layer" yLabel={unit} provenance={[]}
            series={series.slice(0, 1).map((s) => ({ ...s, label: "Inspected direction" }))}
            note={runs[0] && unmeasuredLayers(runs[0], key).join(" · ")} />
        ))}
      </div>
      {nextAction && <div className="actions">{nextAction}</div>}
      <details>
        <summary>Layer metrics</summary>
        <Identifier label="Model revision" value={result.model.revision} />
        <Identifier label="Model repository" value={result.model.repo} />
        {runs.map((r, i) => (
          <div key={i}>
            <Identifier label={`Run ${i + 1} source`} value={r.source} />
            {r.causal.provenance.harmless_prompt_set_hash &&
              <Identifier label={`Run ${i + 1} harmless prompt set`} value={r.causal.provenance.harmless_prompt_set_hash} />}
            <p>Operation {r.causal.provenance.operation ?? "not recorded"}</p>
            {r.metrics.reference_names.map((name, j) => <Identifier key={j} label={`Run ${i + 1} reference`} value={name} />)}
          </div>
        ))}
        {[...promptSets].map((value) => value && <Identifier key={value} label="Prompt set" value={value} />)}
        {result.caveats.length > 0 && <ul className="muted">
          {result.caveats.map((c) => <li key={c}>{c}</li>)}
        </ul>}
        {headline.map(({ key, unit, series }) => (
          <LineChart key={key} title={`${unit} across runs and baselines`} xLabel="Layer" yLabel={unit}
            series={series} provenance={key === "first_token_kl_nats" ? klProv : causalProv}
            note={runs.flatMap((r, i) => unmeasuredLayers(r, key).map((s) => `Run ${i + 1} · ${s}`)).join(" · ")} />
        ))}
        {hasRefusalMass(result) && (
          <LineChart
            title="Refusal-opening probability mass shift per layer"
            xLabel="layer"
            yLabel="probability mass"
            series={causalSeries(result, "refusal_opening_mass_shift_proxy")}
            provenance={causalProv}
          />
        )}
        {METRICS.map(({ metric, title, y, ref }) => {
          const { series, inapplicable } = metricSeries(result, metric);
          return (
            <LineChart
              key={metric}
              title={title}
              xLabel="layer"
              yLabel={y}
              series={series}
              provenance={metricProv}
              refLines={ref ? [ref] : []}
              note={inapplicable.join("; ") || undefined}
            />
          );
        })}
        {runs.map((run, i) => (
          <Heatmap
            key={i}
            title={`Cosine between layer directions · ${runLabel(run, i)}`}
            rowLabel="layer"
            colLabel="layer"
            rows={run.layers}
            cols={run.layers}
            values={run.metrics.metrics.layer_cosine}
            provenance={metricProv[i]!}
            cellNote={cosineCellNote(run)}
          />
        ))}
        {refs.length ? (
          <LineChart
            title="Cosine to known directions"
            xLabel="layer"
            yLabel="cosine"
            series={refs}
            provenance={metricProv}
            yDomain={[-1, 1]}
          />
        ) : (
          <p className="muted">
            Select reference directions to measure their cosine.
          </p>
        )}
        {result.overlays.length > 0 && (
          <LineChart
            title="Cosine between overlaid runs per layer"
            xLabel="layer"
            yLabel="cosine"
            series={overlaySeries(result)}
            provenance={result.overlays.map((o) => compactProvenance(seriesProvenance(o.provenance)))}
            yDomain={[-1, 1]}
          />
        )}
      </details>
      <details>
        <summary>Token effects</summary>
        <h3>Logit lens</h3>
        <label className="form-row">
          Layer{" "}
          <select value={layer} onChange={(e) => setLayer(Number(e.target.value))}>
            {result.layers.map((l) => (
              <option key={l} value={l}>
                {l}
              </option>
            ))}
          </select>
        </label>
        {runs.map((run, i) => {
          const lens = lensAt(run, layer);
          return lens ? (
            <BarPairs
              key={i}
              title={`Tokens the direction promotes and suppresses at layer ${layer} · ${runLabel(run, i)}`}
              unit={run.lens.unit}
              color={seriesColor(i)}
              provenance={compactProvenance(seriesProvenance(run.lens.provenance))}
              {...lens}
              note={run.lens.provenance.measurement}
            />
          ) : (
            <p key={i} className="muted">
              {runLabel(run, i)} · Unmeasured at layer {layer}.
            </p>
          );
        })}
        <h3>Per-token projection</h3>
        {runs.map((run, i) =>
          run.live ? (
            <TokenStrip
              key={i}
              title={`Projection of each prompt token at layer ${run.live.provenance.layer_indices.join(", ")} · ${runLabel(run, i)}`}
              tokens={run.live.values}
              unit={run.live.unit}
              nullValues={run.live.nulls.random_direction.values}
              provenance={compactProvenance(seriesProvenance(run.live.provenance))}
              note="A single prompt is an anecdote."
            />
          ) : null,
        )}
        {runs.every((r) => !r.live) && <p className="empty">No prompt recorded for this run.</p>}
      </details>
    </section>
  );
}
