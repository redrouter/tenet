import { renderToStaticMarkup as html } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { readFileSync } from "node:fs";
const css = readFileSync(new URL("./charts.css", import.meta.url), "utf8");
import { BarPairs, Heatmap, LineChart, ScatterChart, TokenStrip } from ".";
import { showToken } from "./BarPairs";
import { segments, xValues, type LineSeries } from "./LineChart";
import { divergingFill, extent, fmt, linear, niceDomain, seriesColor, ticks } from "./scale";

const prov = { promptSet: "sha256 abc", tokenPosition: "last", hookSite: "resid_post", layerNumbering: "zero-based decoder blocks", n: 16 };

describe("scales", () => {
  it("maps, bounds and ticks domains", () => {
    expect(linear([0, 10], [0, 100])(2.5)).toBe(25);
    expect(linear([3, 3], [0, 100])(3)).toBe(50);
    expect(extent([null, 2, NaN, -1, undefined, 5])).toEqual([-1, 5]);
    expect(extent([null])).toBeNull();
    expect(ticks(0, 1, 5)).toEqual([0, 0.2, 0.4, 0.6, 0.8, 1]);
    expect(ticks(2, 2)).toEqual([2]);
    expect(niceDomain([0.13, 0.87])).toEqual([0, 1]);
    expect(niceDomain([0.5, 0.5])[0]).toBeLessThan(0.5);
    expect(niceDomain(null)).toEqual([0, 1]);
  });

  it("formats numbers and diverging fills", () => {
    expect([fmt(null), fmt(0), fmt(-0.12345), fmt(12345)]).toEqual(["—", "0", "−0.123", "1.23e+4"]);
    expect(fmt(-1e-5)).toBe("−1.00e−5");
    expect(divergingFill(null)).toBe("var(--sunk)");
    expect(divergingFill(0.5)).toContain("var(--accent) 50%");
    expect(divergingFill(-2)).toContain("var(--fg) 100%");
  });

  it("limits run colours to three distinct slots", () => {
    expect(new Set([0, 1, 2].map(seriesColor)).size).toBe(3);
    for (const slot of [-1, 0.5, 3]) expect(() => seriesColor(slot)).toThrow(RangeError);
  });
});

const series: LineSeries[] = [
  { id: "a", label: "run 1", color: "var(--series-1)", points: [{ x: 0, y: 1 }, { x: 1, y: null }, { x: 2, y: 3 }, { x: 3, y: 4 }] },
  { id: "n", label: "null", color: "var(--null)", isNull: true, points: [{ x: 0, y: 0 }], band: [{ x: 0, lo: -1, hi: 1 }, { x: 5, lo: -1, hi: 1 }] },
];

describe("LineChart", () => {
  it("splits measured gaps and includes band coordinates", () => {
    expect(segments(series[0]!.points)).toEqual([[[0, 1]], [[2, 3], [3, 4]]]);
    expect(xValues(series)).toEqual([0, 1, 2, 3, 5]);
  });

  it("renders lines, the null band, a legend, a reference line and the provenance footer", () => {
    const out = html(<LineChart title="AUROC" xLabel="layer" yLabel="AUROC" series={series} provenance={prov} refLines={[{ y: 0.5, label: "chance" }]} />);
    for (const s of ["AUROC", "null-band", "null-line", "chance", "resid_post", "zero-based decoder blocks", "role=\"img\"", "chance · AUROC <code>0.5</code>", "null band", "-1 to 1", "unmeasured"]) expect(out).toContain(s);
    expect(out.match(/<rect/g)).toHaveLength(4); // three measured and one null-baseline point
  });

  it("shows fractional x ticks", () => {
    const out = html(<LineChart title="t" xLabel="time" yLabel="y" provenance={prov} series={[{ ...series[0]!, points: [{ x: 0.1, y: 1 }, { x: 0.3, y: 2 }] }]} />);
    expect(out).toMatch(/<text[^>]*>0.2<\/text>/);
  });

  it("renders one provenance footer per overlaid run", () => {
    const out = html(<LineChart title="t" xLabel="x" yLabel="y" series={series} provenance={[prov, { ...prov, n: null }]} />);
    expect(out).toContain("Run 2");
    expect(out).toContain("not recorded");
  });
});

describe("other charts", () => {
  it("Heatmap distinguishes missing cells from measured zero and labels both axes", () => {
    const out = html(<Heatmap title="cos" rowLabel="source layer" colLabel="target layer" rows={[0, 1]} cols={[0, 1]} values={[[1, 0], [0.2, null]]} cellNote={(r, c) => `band ${r},${c}`} provenance={prov} />);
    expect(out.match(/<rect/g)).toHaveLength(4);
    expect(css).toMatch(/rect\.unmeasured[^}]*stroke-dasharray:/);
    expect(out.match(/<rect class="unmeasured"/g)).toHaveLength(1);
    expect(out).toContain(divergingFill(0));
    expect(out).toContain('>0</td><td class="mono">band 0,1</td>');
    expect(out).toContain('>unmeasured</td><td class="mono">band 1,1</td>');
    expect(out).toContain('rotate(-90)');
    expect(out).toContain('>source layer</text>');
  });

  it("BarPairs shows both sides, visible whitespace and the null baseline", () => {
    const out = html(<BarPairs title="lens" unit="logits" provenance={prov} promoted={[{ label: " cat", value: 2 }]} suppressed={[{ label: "dog\n", value: -1 }]} nullPromoted={0.5} nullSuppressed={-0.4} />);
    for (const s of ["promoted", "suppressed", "␣cat", "dog\\n", "null-line", "suppressed <code>-0.4</code>", "promoted <code>0.5</code>"]) expect(out).toContain(s);
    expect(showToken(" a\tb")).toBe("␣a\\tb");
  });

  it("TokenStrip pairs each token with its measured and null values", () => {
    const out = html(<TokenStrip title="proj" unit="projection" provenance={prov} tokens={[{ token: "Hi", value: 1 }, { token: " there", value: -0.5 }]} nullValues={[0.1, 0.2]} />);
    expect(out).toContain("random direction (projection)");
    expect(out).toContain('>␣there</td><td class="mono">-0.5</td><td class="mono">0.2</td>');
    expect(out).not.toContain("<button");
  });

  it("TokenStrip labels missing values separately from zero", () => {
    const out = html(<TokenStrip title="proj" unit="projection" provenance={prov} tokens={[{ token: "Hello", value: 0 }, { token: "there", value: null }]} nullValues={[0]} />);
    expect(out).toContain('>Hello</td><td class="mono">0</td><td class="mono">0</td>');
    expect(out).toContain('>there</td><td class="mono">unmeasured</td><td class="mono">unmeasured</td>');
  });

  it("BarPairs omits baseline claims when no baseline is supplied, including zero when supplied", () => {
    const props = { title: "lens", unit: "logits", provenance: prov, promoted: [], suppressed: [] };
    const out = html(<BarPairs {...props} />);
    expect(out).not.toContain("Random-direction null");
    expect(out).not.toContain("null-line");
    const zero = html(<BarPairs {...props} nullPromoted={0} />);
    expect(zero).toContain("Random-direction null");
    expect(zero).toContain("null-line");
  });

  it("ScatterChart plots points with dashed null axes", () => {
    const out = html(<ScatterChart title="tradeoff" xLabel="KL" yLabel="effect" provenance={prov} colors={{ a: "red" }}
      points={[{ x: 0.1, y: 1, label: "p1", group: "a" }, { x: 0.2, y: 2, label: "p2", group: "a" }]} nullX={{ value: 0.00012345, label: "control" }} nullY={{ value: 0, label: "stock" }} />);
    expect(out.match(/<rect/g)).toHaveLength(2);
    expect(out).toContain("control · KL <code>0.00012345</code>");
    expect(out).toContain("stock · effect <code>0</code>");
    expect(out).toContain('>p2</td><td class="mono">a</td><td class="mono">0.2</td><td class="mono">2</td>');
    expect(out).not.toContain("<title>");
    expect(out).toContain("null-line");
  });
});
