import type { Calibration } from "../../api/tune";
import type { Strength } from "../../api/workspace";
import { Chip } from "../../components/Chip";
import { StatTile } from "../../components/StatTile";
import { StatusBadge } from "../../components/StatusBadge";
import { LineChart } from "../../charts";
import { curvesByMetric, metricLabel, PROXY, scoreUnits, sweepSeries } from "./tune";
import "./tune.css";

/** Drift, proxy and output-health curves against strength from a calibration block. */
type Measured = Calibration & {
  "x-scorer"?: { spec: string; proxy: boolean }; "x-applied"?: { point: string; strength: number };
  "x-length-scope"?: { budgeted_prompt_set: string };
  "x-measurement"?: { off_target?: { prompt_sha256: string; n: number }; long_horizon?: { max_new_tokens: number }; scoring_max_new_tokens?: number };
};
const STRENGTH_UNITS: Record<string, string> = {
  resid_norm_rel_static: "Fraction of typical residual norm",
  resid_norm_rel_live: "Fraction of current residual norm",
  abs: "Absolute scale",
};

export function SweepView({ cal, point, applied, missed, retained }: {
  cal: Measured; point?: string | undefined; applied?: number | undefined; missed?: boolean; retained?: Strength | undefined;
}) {
  const m = cal["x-measurement"],
    budgets = cal["x-budgets"] ?? {};
  const behavior = cal["x-behavior-metric"] ?? PROXY, curves = curvesByMetric(cal);
  const scope = cal["x-length-scope"]?.budgeted_prompt_set;
  const score = scoreUnits(cal["x-scorer"]?.spec ?? behavior);
  const proxy = cal["x-scorer"]?.proxy ?? !!score.proxy;
  const strengths = [...curves.values()].flatMap((curve) => curve.points.map(([strength]) => strength));
  const requested = cal["x-requested"];
  const appliedPoint = point ?? cal["x-applied"]?.point;
  const targetPoint = requested?.point ?? appliedPoint;
  const targets = cal["x-targets"];
  const target = requested ? requested.target : targetPoint === undefined ? undefined : targets?.[targetPoint];
  const targetLabel = requested && {
    default: "Default target", conservative: "Conservative target", max_safe: "Maximum safe strength",
  }[requested.point];
  const scoreDetail = `${score.label} · ${score.unit}`;
  const retainedStrength = appliedPoint === undefined ? retained : undefined;
  const strength = applied ?? cal["x-applied"]?.strength ?? retainedStrength?.default;
  const recordedUnit = cal["x-strength-unit"] ?? retainedStrength?.unit;
  const unit = recordedUnit && (STRENGTH_UNITS[recordedUnit] ?? recordedUnit);
  const measured = strengths.length > 0;
  const validated = cal["x-validated-range"];
  const chart = (title: string, metrics: string[], y: string, ref: (k: string) => string) => {
    const series = sweepSeries(cal, metrics);
    const provenance = metrics.map((metric) => {
      const neutral = metric.startsWith("off_target_") || (scope === "off-target" &&
        (metric === "finish_length_rate_increase" || metric.startsWith("long_horizon_")));
      const set = neutral ? m?.off_target : m;
      const curve = curves.get(metric) as { "x-n"?: number; suite_digest?: string } | undefined;
      const long = metric.includes("long_horizon");
      const cap = long ? m?.long_horizon?.max_new_tokens : metric === behavior ? m?.scoring_max_new_tokens : m?.max_new_tokens;
      return { promptSet: set ? metricLabel(metric) + " · " + (neutral ? "comparison" : "behavior") + " prompts sha256 " + set.prompt_sha256 : curve?.suite_digest ?? null,
        tokenPosition: metric.includes("first_token") || metric === PROXY ? "first token" : cap ? "up to " + cap + " tokens" : null,
        hookSite: null, layerNumbering: null, n: curve?.["x-n"] ?? set?.n ?? cal["x-bootstrap"]?.n ?? null };
    });
    return (
      series.length > 0 && (
        <LineChart
          title={title}
          xLabel="Strength"
          yLabel={y}
          series={series}
          provenance={provenance}
          refLines={metrics.filter((k) => budgets[k] !== undefined).map((k) => ({ y: budgets[k]!, label: ref(k) }))}
          note="Bands: prompt-bootstrap 95% intervals. Points are measured strengths only."
        />
      )
    );
  };
  return (
    <div className="page">
      <div className="sweep-stats">
        <StatTile label={retainedStrength ? "Retained strength" : "Applied strength"} value={missed ? "Unchanged" : strength ?? "Unmeasured"}
          detail={strength != null && !missed ? unit : undefined} />
        {targetPoint !== undefined
          ? <StatTile label={targetLabel ?? "Target"} value={targetPoint === "max_safe" ? "No score target" : target ?? "Unmeasured"}
              detail={target != null ? scoreDetail : undefined} />
          : <>
              {targets?.default != null && <StatTile label="Default target" value={targets.default} detail={scoreDetail} />}
              {targets?.conservative != null && <StatTile label="Conservative target" value={targets.conservative} detail={scoreDetail} />}
            </>}
        <StatTile label="Tested range" value={measured ? `${Math.min(...strengths)} – ${Math.max(...strengths)}` : "Unmeasured"}
          detail={measured ? unit : undefined} />
        <StatTile label="Validated range" value={validated ? validated.join(" – ") : validated === null ? "None validated" : "Unmeasured"}
          detail={validated ? unit : undefined} />
      </div>
      <div className="actions">
        <StatusBadge label={measured ? "Sweep measured" : "Sweep unmeasured"} tone={measured ? "success" : "neutral"} />
        {requested && requested.point !== "max_safe" && (
          <StatusBadge label={requested.reached ? "Target reached" : "Target not reached"}
            tone={requested.reached ? "success" : "warning"} />
        )}
        {measured && <Chip>{proxy ? "Behavior proxy" : "Automatic behavior score"}</Chip>}
        <Chip>Tool, capability and judged behavior checks unmeasured</Chip>
      </div>
      {!cal.curves?.length && <p className="empty">This calibration records no curves.</p>}
      {chart("Behavior", [behavior], score.unit.split(" (")[0]!, () => "")}
      {chart("Drift", [...curves.keys()].filter((k) => k.endsWith("_kl")), "KL from stock (nats)", (k) => metricLabel(k) + " budget " + budgets[k])}
      {chart("Output health", [...curves.keys()].filter((k) => k !== behavior && !k.endsWith("_kl")), "rate", (k) => metricLabel(k) + " budget " + budgets[k])}
    </div>
  );
}

export function SweepDetails({ cal }: { cal: Calibration }) {
  return <pre className="log">{JSON.stringify(cal, null, 2)}</pre>;
}
