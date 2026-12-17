"use strict";
const el = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => "&#" + c.charCodeAt(0) + ";");
const num = (n) => (n == null ? "—" : n.toLocaleString("en-US"));
const pct = (n) => (n == null ? "—" : (100 * n).toFixed(2) + "%");
const link = (id, label = id, sha = "") => {
  const url = id.split("/").map(encodeURIComponent).join("/");
  return (
    '<a title="' +
    esc(id) +
    '" href="https://huggingface.co/' +
    esc(url) +
    (sha ? "/tree/" + encodeURIComponent(sha) : "") +
    '">' +
    esc(label) +
    "</a>"
  );
};
const bar = (n) =>
  '<span class="track"><em style="width:' + Math.min(100, Math.max(0, n * 100)) + '%"></em></span>';
const label = (s) => s.replaceAll("-", " ").replace(/\bflash\b/g, "Flash");
const reasons = {
  ready: "Aligned",
  duplicate: "Identical files",
  gated: "Access required",
  other_format: "Other format",
  dtype_or_count_mismatch: "Different layout",
  review: "Parent uncertain",
  no_weights: "No weights",
};
const stats = (rows) => [rows.reduce((s, r) => s + r.changed, 0), rows.reduce((s, r) => s + r.total, 0)];
function showFamily(f) {
  el("family").textContent = label(f.name);
  el("choose").value = f.name;
  for (const b of el("overview").querySelectorAll("button"))
    b.setAttribute("aria-pressed", String(b.value === f.name));
  el("source").textContent = f.base + " @ " + f.sha.slice(0, 8) + " ↗";
  el("source").href = "https://huggingface.co/" + f.base + "/tree/" + f.sha;
  const n = f.rows.filter((r) => r.kind !== "aligned").length;
  el("detailText").innerHTML =
    "<p>" +
    num(f.candidates) +
    " catalog entries · " +
    f.blocked +
    " gated · " +
    f.copies +
    " duplicate listings" +
    (n
      ? " · " +
        n +
        (n === 1 ? " exploratory scan" : " exploratory scans") +
        " excluded from similarity scores"
      : "") +
    "</p>";
  el("releases").innerHTML = f.rows
    .map((r) => {
      const cells = r.depth
        .map(
          ([i, v]) =>
            '<span class="cell" title="Layer ' +
            i +
            " · " +
            pct(v) +
            '" style="background:rgba(91,249,186,' +
            (v === 0 ? 0.055 : Math.min(1, Math.max(0.18, 1 + Math.log10(v) / 3.5))) +
            ')"></span>',
        )
        .join("");
      let tag =
        r.kind === "mapped" ? " · remapped layout" : r.kind === "unconfirmed" ? " · parent uncertain" : "";
      return (
        "<tr><td>" +
        link(r.id, r.id.split("/")[0] + " ↗", r.sha) +
        "<small>" +
        esc(r.id.split("/").pop()) +
        "</small>" +
        (tag || r.copies
          ? "<small>" + esc((r.copies ? r.copies + " matching listings" : "") + tag) + "</small>"
          : "") +
        "</td><td>" +
        num(r.downloads) +
        "</td><td>" +
        r.changed +
        " / " +
        r.total +
        "</td><td>" +
        pct(r.norm) +
        "</td><td>" +
        cells +
        "</td><td>" +
        num(r.k95) +
        "</td></tr>"
      );
    })
    .join("");
  el("pairtext").textContent = f.pairs.length
    ? "Median signed cosine across matrices changed in both releases. A score near +1 means similar directions. Check the number of shared samples before interpreting a score."
    : "Fewer than two releases passed the same-layout and parent checks. No similarity score is available.";
  const short = (id) =>
    id.split("/")[0] +
    (f.rows.filter((r) => r.id.split("/")[0] === id.split("/")[0]).length > 1
      ? " · " + f.rows.find((r) => r.id === id).sha.slice(0, 6)
      : "");
  heatmap(f, short);
  el("pairs").innerHTML = f.pairs.length
    ? "<table><thead><tr><th>Release A</th><th>Release B</th><th>Both changed</th><th>Equal changed blocks</th><th>Cosine</th></tr></thead><tbody>" +
      f.pairs
        .map(
          (p) =>
            "<tr><td>" +
            link(p.left, short(p.left)) +
            "</td><td>" +
            link(p.right, short(p.right)) +
            "</td><td>" +
            p.nonzero_pairs +
            " / " +
            p.shared +
            "</td><td>" +
            p.identical_changed +
            "</td><td>" +
            (p.median_cosine == null ? "—" : bar((p.median_cosine + 1) / 2) + p.median_cosine.toFixed(3)) +
            "</td></tr>",
        )
        .join("") +
      "</tbody></table>"
    : "";
}
function heatmap(f, short) {
  const box = el("heat");
  box.replaceChildren();
  const ids = f.rows.filter((r) => r.kind === "aligned").map((r) => r.id);
  if (ids.length < 3) return;
  const select = document.createElement("div");
  const grid = document.createElement("div");
  grid.className = "grid";
  grid.style.gridTemplateColumns = "minmax(110px,190px) repeat(" + ids.length + ", 25px)";
  const cell = (tag, text) => {
    const item = document.createElement(tag);
    item.textContent = text;
    grid.append(item);
    return item;
  };
  cell("span", "");
  ids.forEach((_, i) => cell("span", i + 1));
  for (const [i, a] of ids.entries()) {
    cell("div", i + 1 + "  " + short(a));
    for (const [j, b] of ids.entries()) {
      if (i === j) {
        cell("span", "·");
        continue;
      }
      const p = f.pairs.find((p) => [p.left, p.right].includes(a) && [p.left, p.right].includes(b));
      const v = p.median_cosine,
        text =
          short(a) +
          " × " +
          short(b) +
          "  /  " +
          (v == null ? "undefined" : v.toFixed(3)) +
          "  /  " +
          p.nonzero_pairs +
          " shared nonzero samples";
      const item = cell("button", v == null ? "–" : "");
      item.title = text;
      item.setAttribute("aria-label", text);
      item.style.background =
        v == null
          ? "#0b1d33"
          : "color-mix(in srgb, " +
            (v < 0 ? "#369bff" : "#54f2a9") +
            " " +
            (6 + 94 * Math.abs(v)) +
            "%, #0b1d33)";
      item.onmouseenter =
        item.onfocus =
        item.onclick =
          () => {
            select.textContent = text;
          };
    }
  }
  select.textContent =
    "Select a cell to inspect a pair. Mint is positive, blue is negative and dark cells are near zero.";
  select.className = "note";
  select.setAttribute("aria-live", "polite");
  box.append(grid, select);
}
function catalog(rows) {
  let page = 0;
  function draw() {
    const q = el("search").value.toLowerCase().trim(),
      status = el("state").value,
      family = el("filter").value;
    const hits = rows.filter(
      (r) =>
        (!status || r.status === status) &&
        (!family || r.family === family) &&
        (r.target + " " + (r.duplicate_of || "")).toLowerCase().includes(q),
    );
    const key = el("sort").value;
    hits.sort((a, b) => b[key] - a[key]);
    el("matches").innerHTML = hits
      .slice(page * 10, page * 10 + 10)
      .map(
        (r) =>
          "<tr><td>" +
          link(r.target, r.target, r.target_sha) +
          "</td><td>" +
          num(r.downloads) +
          "</td><td>" +
          num(r.likes) +
          "</td><td>" +
          esc(reasons[r.status] || r.status) +
          (r.measured ? " · sampled" : "") +
          (r.duplicate_of ? link(r.duplicate_of, "= " + r.duplicate_of) : "") +
          "</td></tr>",
      )
      .join("");
    el("count").textContent = hits.length
      ? page * 10 + 1 + "–" + Math.min(page * 10 + 10, hits.length) + " of " + hits.length
      : "No matching repositories";
    el("prev").disabled = !page;
    el("next").disabled = (page + 1) * 10 >= hits.length;
  }
  for (const id of ["search", "filter", "sort", "state"])
    el(id).oninput = () => {
      page = 0;
      draw();
    };
  el("prev").onclick = () => {
    page--;
    draw();
  };
  el("next").onclick = () => {
    page++;
    draw();
  };
  draw();
}
function render({ date, found, families, catalog: rows, checks = [] }) {
  const releases = families.flatMap((f) => f.rows);
  el("stamp").textContent = "WEIGHT ANALYSIS   /   " + date;
  el("stats").innerHTML = [
    [rows.length, "Candidate repositories"],
    [releases.length, "Releases sampled"],
    [rows.filter((r) => r.duplicate_of).length, "Duplicate listings"],
    [rows.filter((r) => r.blocked).length, "Gated repositories"],
  ]
    .map(([n, t]) => "<div><strong>" + num(n) + "</strong>" + t + "</div>")
    .join("");
  el("overview").innerHTML =
    '<div class="chart head"><span>Base model</span><span>Changed matrices</span><span>Share</span><span>Scans</span><span>Duplicates</span></div>';
  for (const f of families) {
    const [n, total] = stats(f.rows),
      b = document.createElement("button");
    b.className = "chart";
    b.value = f.name;
    b.innerHTML =
      "<span>" +
      esc(label(f.name)) +
      "</span>" +
      bar(total ? n / total : 0) +
      "<span>" +
      (total ? Math.round((100 * n) / total) + "%" : "—") +
      "</span><span>" +
      f.rows.length +
      "</span><span>" +
      f.copies +
      "</span>";
    b.title = n + " of " + total + " sampled matrices changed";
    b.onclick = () => {
      showFamily(f);
      el("detail").scrollIntoView();
    };
    el("overview").append(b);
    for (const id of ["choose", "filter"]) el(id).add(new Option(label(f.name), f.name));
  }
  el("choose").onchange = (e) => showFamily(families.find((f) => f.name === e.target.value));
  for (const [id, name] of Object.entries(reasons)) el("state").add(new Option(name, id));
  el("discovery").textContent =
    "Search " +
    num(found) +
    " Hugging Face listings by base tag, aliases and release keywords. Pin candidate commits. Monthly downloads include repacks. Private or untagged releases may be missing.";
  if (!releases.length) {
    catalog(rows);
    return;
  }
  const top = releases.reduce((a, b) => (a.copies >= b.copies ? a : b));
  el("finding").innerHTML =
    "<b>Largest identical set</b><p>" +
    link(top.id) +
    " and " +
    top.copies +
    " other listings share every top-level weight file hash. <a id=groupLink href=#catalog>See matching listings →</a></p>";
  if (checks.length) {
    const p = checks.find((item) => item.left.split("/")[0] !== item.right.split("/")[0]) || checks[0];
    el("finding").innerHTML +=
      "<b>Closer look · " +
      esc(label(p.family)) +
      "</b><p>" +
      link(p.left, p.left.split("/")[0]) +
      " and " +
      link(p.right, p.right.split("/")[0]) +
      " matched on " +
      p.equal +
      " of " +
      p.total +
      " sampled blocks in a second pass across " +
      p.depth +
      " layers, with 64 rows per matrix. " +
      (p.changed_files?.length === 1
        ? "They share " +
          num(p.shared_files) +
          " of " +
          num(Object.keys(p.shards[0]).length) +
          " weight files. Only <code>" +
          esc(p.changed_files[0]) +
          "</code> differs."
        : "Their complete file sets differ.") +
      "</p>";
  }
  el("groupLink").onclick = () => {
    el("filter").value = el("state").value = "";
    el("search").value = top.id;
    el("search").dispatchEvent(new Event("input"));
  };
  showFamily(families[0]);
  catalog(rows);
}
fetch("study.json")
  .then((r) => r.json())
  .then(render)
  .catch(() => {
    el("stats").textContent = "Study unavailable. Reload to retry.";
  });
