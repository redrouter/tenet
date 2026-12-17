import { useId, useState } from "react";
import { Link } from "react-router";
import type { BoardResponse, BoardRow, Metric, Score } from "../../api/commands";
import { api } from "../../api/client";
import { workspaceApi, type ModelSpec } from "../../api/workspace";
import { Chip } from "../../components/Chip";
import { CopyCommand } from "../../components/CopyCommand";
import { signed } from "../../components/Diff";
import { DocsLink } from "../../components/DocsLink";
import { EmptyState } from "../../components/EmptyState";
import { InfoTip } from "../../components/InfoTip";
import { useLoad } from "../Concept/useLoad";
import {
  ARTIFACT_ONLY, armsOf, axesFor, entryCount, groupsFor, label, stylesOf, tradeoffPoints, tradeoffN, type View,
} from "./board";
import { metricNames, RecordDetails } from "./RecordDetails";
import { num as fmt, TradeoffPlot } from "./TradeoffPlot";
import "./leaderboard.css";

const BOARD_GUIDE = "https://github.com/redrouter/tenet/blob/main/docs/leaderboard.md";
const REPORTS = "/evaluate?view=report";

function rankingHelp(view: View) {
  if (view === ARTIFACT_ONLY) return "Artifact-only entries have no reproducible recipe and are unranked.";
  if (view === "serving_performance") return "Reproducible entries are ranked by lower time to first token and higher throughput on the same workload.";
  if (view === "behavior_steering") return "Reproducible entries need unseen headline scores and a significant improvement over the system-prompt baseline. Ranks compare that improvement, lower first-64-token KL, and higher capability retained.";
  return "Ranks compare higher target success, lower first-64-token KL, and higher capability retained. Only reproducible entries with unseen headline scores qualify.";
}

function Headline({ score }: { score: Score | undefined }) {
  return score ? <><span className="mono">{fmt(score.value)}</span><div className="leaderboard-meta muted">{score.exposure}</div></> :
    <span className="muted">Unmeasured</span>;
}

function PairedChange({ difference, reference }: { difference: Score["difference"] | undefined; reference?: boolean }) {
  if (!difference) return <span className="muted">{reference ? "—" : "Unmeasured"}</span>;
  return <>
    <span className="mono">{signed(difference.estimate, 3)}</span>
    {!difference.significant && <div className="leaderboard-meta muted">not significant</div>}
  </>;
}

function RecordRows({ row, cohort, metric, models }: { row: BoardRow; cohort: unknown[]; metric: Metric; models: ModelSpec[] }) {
  const detailsId = useId();
  const [expanded, setExpanded] = useState(false);
  const s = row.submission;
  const candidate = s.report.candidate;
  const score = candidate.scores.find((item) => item.metric === metric);
  const model = s.config.reproducible && models.find((m) => m.repo === s.base.repo && m.revision === s.base.revision);

  return <tbody>
    <tr>
      <th scope="row">
        <strong className="leaderboard-model">{s.base.repo}</strong>
        <div className="leaderboard-suite muted">{s.report.suite} · <code>{candidate.style}</code></div>
        <div className="leaderboard-chips"><Chip>{label(s.track)}</Chip><Chip>{label(s.tier)}</Chip></div>
      </th>
      <td className="leaderboard-rank mono">{row.rank ?? "unranked"}</td>
      <td className="leaderboard-number"><Headline score={score} /></td>
      <td className="leaderboard-number"><PairedChange difference={score?.difference} /></td>
      <td className="leaderboard-actions">
        <button type="button" aria-controls={detailsId} aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>Record details</button>
        {model && <Link to={`/extract?${new URLSearchParams({ model: model.name, revision: model.revision })}`}>Use base model</Link>}
      </td>
    </tr>
    {armsOf(row).slice(1).map(({ role, arm }) => {
      const score = arm.scores.find((item) => item.metric === metric);
      return <tr key={role} className="leaderboard-reference">
        <th scope="row">{role}</th>
        <td className="leaderboard-rank muted">Reference</td>
        <td className="leaderboard-number"><Headline score={score} /></td>
        <td className="leaderboard-number"><PairedChange difference={score?.difference} reference /></td>
        <td />
      </tr>;
    })}
    <tr hidden={!expanded}>
      <td id={detailsId} colSpan={5}>{expanded && <RecordDetails row={row} cohort={cohort} />}</td>
    </tr>
  </tbody>;
}

function GroupTable({ rows, cohort, models }: { rows: BoardRow[]; cohort: unknown[]; models: ModelSpec[] }) {
  const id = useId();
  const labelledBy = `${id}-model ${id}-suite`;
  const first = rows[0]!.submission;
  const serving = first.track === "serving_performance";
  const metric = serving ? "tokens_per_second" : "target_success";
  return (
    <>
      <h2 id={`${id}-model`}><code>{first.base.repo} @ {first.base.revision}</code></h2>
      <p id={`${id}-suite`} className="muted">{first.report.suite} @ <code>{first.report.suite_revision}</code></p>
      <div className="table-wrap leaderboard-scroll" tabIndex={0} role="region" aria-labelledby={labelledBy}>
        <table className="table leaderboard-table" aria-labelledby={labelledBy}>
          <thead><tr>
            <th scope="col">Model and suite</th>
            <th scope="col" className="leaderboard-rank">Rank</th>
            <th scope="col" className="leaderboard-number">{metricNames[metric]}</th>
            <th scope="col" className="leaderboard-number">Paired change ({serving ? "tokens/s" : "fraction"})
              <div className="muted">{serving ? "vs stock" : "vs system prompt"}</div>
            </th>
            <th scope="col">Actions</th>
          </tr></thead>
          {rows.map((row) => <RecordRows key={row.submission_id} row={row} cohort={cohort} metric={metric} models={models} />)}
        </table>
      </div>
    </>
  );
}

/** The leaderboard as built by `tenet board build`, read through GET /api/board. */
export function Leaderboard() {
  const [response, retry] = useLoad(() => api.get<BoardResponse>("/api/board"), "board");
  const [models, retryModels] = useLoad(workspaceApi.models, "models");
  const [config, retryConfig] = useLoad(workspaceApi.configuration, "workspace");
  const empty = typeof response === "object" && response && !entryCount(response.board);
  return <><BoardView response={response} retry={retry} models={Array.isArray(models) ? models : []} root={config && typeof config === "object" ? config.root : ""} />
    {response && typeof response === "object" && (empty ? config === undefined || typeof config === "string" : typeof models === "string") &&
      <p className="error">{empty ? "Workspace unavailable." : "Models unavailable."} <button onClick={empty ? retryConfig : retryModels}>Retry</button></p>}
  </>;
}

export function BoardView({ response, root, retry, models = [] }: { response: BoardResponse | string | null; root?: string; retry?: () => void; models?: ModelSpec[] }) {
  const [view, setView] = useState<View>();
  const [style, setStyle] = useState("");
  if (response === null) return <p className="status">Loading leaderboard…</p>;
  if (typeof response === "string") return <p className="error">{response} <button onClick={retry}>Retry</button></p>;
  const { board, source } = response;
  if (!entryCount(board)) {
    return (
      <div className="page">
        <EmptyState message={source === null ? "No leaderboard has been built. The board reads validated aggregate records." : "No leaderboard entries."}
          action={{ label: "Open evaluation reports", to: REPORTS }}>
          <a href={`${BOARD_GUIDE}#commands`}>How to build a board</a>
          {root && <details><summary>Local build command</summary>
            <CopyCommand argv={["board", "build", "--entries", "site/entries", "--out", root.replace(/\/+$/, "") + "/board", "--source", "site"]} />
          </details>}
        </EmptyState>
      </div>
    );
  }
  const active = view ?? board.tracks.find((t) => groupsFor(board, t, "").length) ?? ARTIFACT_ONLY;
  const groups = groupsFor(board, active, style);
  return (
    <div className="page">
      <div className="form leaderboard-filters">
        <label className="form-row">Track
          <select value={active} onChange={(e) => setView(e.target.value as View)}>
            {[...board.tracks, ARTIFACT_ONLY].map((t) => <option key={t} value={t}>{t === ARTIFACT_ONLY ? "Artifact only" : label(t)}</option>)}
          </select>
        </label>
        <label className="form-row">Style
          <select value={style} onChange={(e) => setStyle(e.target.value)}>
            <option value="">All styles</option>
            {stylesOf(board).map((s) => <option key={s} value={s}>{s}</option>)}
          </select>
        </label>
      </div>
      <p className="status">{source} build · Ranks compare results within each group{" "}
        <InfoTip label="How results are ranked" text={rankingHelp(active)} docs={{ href: `${BOARD_GUIDE}#ranking`, label: "Read the ranking guide" }} />
        {" · 95% intervals "}<DocsLink topic="paired intervals" />
      </p>
      {!groups.length && <EmptyState message="No entries match." action={{ label: "Clear filters", onClick: () => { setView(undefined); setStyle(""); } }} />}
      {groups.map((g) => {
        const first = g.rows[0]!.submission;
        const points = tradeoffPoints(g.rows);
        return (
          <section key={JSON.stringify(g.cohort)} className="section">
            <GroupTable rows={g.rows} cohort={g.cohort} models={models} />
            <details><summary>Trade-off plot</summary><TradeoffPlot points={points} axes={axesFor(first.track)} promptSet={`${first.report.suite} @ ${first.report.suite_revision}`} n={tradeoffN(g.rows, points)} /></details>
          </section>
        );
      })}
    </div>
  );
}
