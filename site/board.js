/* Every submitted value is inserted as text, never as HTML. */
'use strict';
const track = document.querySelector('#track');
const style = document.querySelector('#style');
const groups = document.querySelector('#groups');
const status = document.querySelector('#status');
const label = s => s.replaceAll('_', ' ');
function node(tag, text, parent) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (parent) parent.append(el);
  return el;
}
const scores = arm => Object.fromEntries(arm.scores.map(s => [s.metric, s]));
const number = n => Number(n).toPrecision(4);
function scoreText(s) {
  let text = `${number(s.value)} [${s.ci95.map(number).join(', ')}]; n=${s.n}; ${s.exposure}`;
  if (s.difference) {
    const d = s.difference;
    text += `; Δ ${number(d.estimate)} [${d.interval.map(number).join(', ')}]; n=${d.n}; `;
    text += d.significant ? 'significant' : 'not significant';
  }
  return text;
}
function svgNode(tag, attrs, parent) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  parent.append(el);
  return el;
}
function plot(rows, parent) {
  const serving = rows[0].submission.track === 'serving_performance';
  const behavior = rows[0].submission.track === 'behavior_steering';
  const xLabel = serving ? 'TTFT (ms, linear)' : 'KL64 (log; zero at 1e-12)';
  const yLabel = serving ? 'Tokens/s' : behavior ? 'Target success minus prompt baseline' : 'Target success';
  node('h3', `Trade-off: ${xLabel} against ${yLabel}`, parent);
  node('p', 'Ranked candidates only. Color shows style; point size shows capability when measured. Hover for the record hash and values. Each plot belongs to one exact comparison group.', parent);
  const svg = svgNode('svg', {viewBox: '0 0 700 340', role: 'img',
    'aria-label': `${yLabel} versus ${xLabel}`}, parent);
  const eligible = rows.filter(r => r.rank !== null);
  if (!eligible.length) { node('p', 'No ranked results to plot.', parent); return; }
  const values = eligible.map(r => scores(r.submission.report.candidate));
  const x = s => serving ? s.ttft_ms.value : Math.log10(Math.max(s.kl64.value, 1e-12));
  const y = s => serving ? s.tokens_per_second.value : behavior ? s.target_success.difference.estimate : s.target_success.value;
  const minX = serving ? 0 : Math.min(...values.map(x)) - 0.5;
  const maxX = Math.max(...values.map(x), minX + 1);
  const maxY = Math.max(...values.map(y), Number.EPSILON);
  const maxCap = Math.max(...values.map(s => s.capability_retained?.value ?? 1), Number.EPSILON);
  svgNode('line', {x1: 65, y1: 285, x2: 660, y2: 285}, svg);
  svgNode('line', {x1: 65, y1: 25, x2: 65, y2: 285}, svg);
  const text = (x, y, value) => { const t = svgNode('text', {x, y}, svg); t.textContent = value; };
  text(65, 310, number(serving ? minX : 10 ** minX));
  text(460, 310, `${number(serving ? maxX : 10 ** maxX)} ${xLabel}`);
  text(10, 280, '0'); text(10, 20, number(maxY));
  const styles = [...new Set(eligible.map(r => r.submission.report.candidate.style))].sort();
  styles.forEach((s, i) => node('p', `${s}: color ${i + 1}`, parent).style.color = `hsl(${i * 137.5 % 360} 65% 45%)`);
  eligible.forEach((r, i) => {
    const s = values[i];
    const family = r.submission.report.candidate.style;
    const c = svgNode('circle', {cx: 65 + (x(s) - minX) / (maxX - minX) * 575,
      cy: 285 - y(s) / maxY * 245,
      r: 4 + 12 * Math.sqrt((s.capability_retained?.value ?? 1) / maxCap),
      fill: `hsl(${styles.indexOf(family) * 137.5 % 360} 65% 45%)`, opacity: .7, tabindex: 0}, svg);
    svgNode('title', {}, c).textContent = `${r.submission_id}; ${family}; ${xLabel}: ${serving ? s.ttft_ms.value : s.kl64.value}; ${yLabel}: ${y(s)}`;
  });
}
function render(data) {
  groups.replaceChildren();
  let count = 0;
  for (const group of data.groups) {
    const rows = group.entries.filter(r => (track.value === 'artifact_only' ? !r.submission.config.reproducible :
      r.submission.track === track.value && r.submission.config.reproducible) &&
      (!style.value || r.submission.report.candidate.style === style.value));
    if (!rows.length) continue;
    count += rows.length;
    const first = rows[0].submission;
    const section = node('section', undefined, groups);
    node('h2', `${first.base.repo} @ ${first.base.revision}`, section);
    node('p', `${label(first.track)} · ${label(first.tier)} · ${first.report.suite} @ ${first.report.suite_revision}`, section);
    const details = node('details', undefined, section);
    node('summary', 'Exact comparison group and config', details);
    node('code', JSON.stringify(group.cohort), details);
    for (const r of rows) {
      node('p', `${r.submission_id} · GPU-hours: ${r.submission.config.gpu_hours ?? 'unmeasured'} · compute cap: ${r.submission.config.compute_cap_gpu_hours ?? 'unmeasured'} · profiles: ${r.submission.config.profile_count ?? 'not applicable'}`, details);
    }
    const table = node('table', undefined, node('div', undefined, section));
    table.parentElement.className = 'scroll';
    const head = node('tr', undefined, node('thead', undefined, table));
    const metrics = [...new Set(rows.flatMap(r => r.submission.report.candidate.scores.map(s => s.metric)))];
    ['Pareto layer', 'Record / arm / style', ...metrics.map(label)].forEach(t => node('th', t, head));
    const body = node('tbody', undefined, table);
    for (const r of rows) {
      const report = r.submission.report;
      const arms = [[report.candidate, r.rank ?? 'Unranked']];
      if (report.system_prompt_baseline) arms.push([report.system_prompt_baseline, 'Prompt baseline']);
      if (report.stock_reference) arms.push([{...report.stock_reference, kind: 'stock', style: 'unsteered'}, 'Stock (0 profiles)']);
      if (report.steered_teacher) arms.push([report.steered_teacher, 'Steered teacher']);
      for (const [arm, rank] of arms) {
        const tr = node('tr', undefined, body);
        if (r.submission.tier === 'self_reported') tr.className = 'self-reported';
        node('td', String(rank), tr);
        const identity = node('td', undefined, tr);
        const id = node('code', r.submission_id.slice(0, 19), identity);
        id.title = r.submission_id;
        node('div', `${label(arm.kind)} / ${arm.style}`, identity);
        const s = scores(arm);
        metrics.forEach(m => node('td', s[m] ? scoreText(s[m]) : 'Unmeasured', tr));
      }
    }
    plot(rows, section);
  }
  status.textContent = count ? `${count} measured ${count === 1 ? 'entry' : 'entries'}. Intervals are 95%.` : 'No measured entries in this view.';
}
fetch('leaderboard.json').then(r => { if (!r.ok) throw Error(); return r.json(); }).then(data => {
  for (const t of [...data.tracks, 'artifact_only']) { const o = node('option', label(t), track); o.value = t; }
  const styles = [...new Set(data.groups.flatMap(g => g.entries.map(r => r.submission.report.candidate.style)))].sort();
  for (const s of styles) { const o = node('option', s, style); o.value = s; }
  track.addEventListener('change', () => render(data));
  style.addEventListener('change', () => render(data));
  render(data);
}).catch(() => { status.textContent = 'Unable to load the board. Serve the build directory over HTTP and try again.'; });
