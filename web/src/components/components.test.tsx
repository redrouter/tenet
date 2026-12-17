import { renderToStaticMarkup as html } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { CopyCommand, copyText, formatCommand, shellQuote } from "./CopyCommand";
import { Diff, isSignificant, signed } from "./Diff";
import { Provenance } from "./Provenance";

describe("CopyCommand", () => {
  it("formats the exact tenet line with POSIX quoting", () => {
    expect(formatCommand(["inspect", "refusal.tenet.safetensors", "--json"])).toBe("tenet inspect refusal.tenet.safetensors --json");
    expect(["two words", "it's", "", "$HOME;rm"].map(shellQuote)).toEqual(["'two words'", `'it'"'"'s'`, "''", "'$HOME;rm'"]);
    expect(formatCommand([])).toBe("tenet");
  });

  it("renders the command and a copy button", () => {
    const out = html(<CopyCommand argv={["eval", "a b"]} />);
    expect(out).toContain("<code>tenet eval &#x27;a b&#x27;</code>");
    expect(out).toContain("<details><summary>Command</summary>");
    expect(out).toMatch(/<button[^>]*>Copy command<\/button>/);
  });

  it("reports whether the copy worked", async () => {
    let copied = "";
    expect(await copyText("tenet x", { writeText: async (t) => void (copied = t) })).toBe("copied");
    expect(copied).toBe("tenet x");
    expect(await copyText("x", { writeText: () => Promise.reject(new Error("denied")) })).toBe("failed");
    expect(await copyText("x", undefined)).toBe("failed");
  });
});

describe("Diff and Provenance", () => {
  it("marks intervals that touch zero as not significant", () => {
    expect([isSignificant(0.1, 2), isSignificant(-2, -0.1), isSignificant(-0.1, 2), isSignificant(0, 2)]).toEqual([true, true, false, false]);
    const out = html(<Diff value={1.25} lo={-0.5} hi={3} level={0.95} method="paired bootstrap" n={64} digits={2} unit=" pts" />);
    for (const s of ["+1.25 pts", "95% CI [−0.50, +3.00]", "n=64", "not significant"]) expect(out).toContain(s);
    expect(html(<Diff value={2} lo={1} hi={3} level={0.95} method="Wilson" n={8} />)).not.toContain("not significant");
    expect(html(<Diff value={2} lo={1} hi={3} level={0.9} method="Wilson" n={8} />)).toContain("90% CI [+1.0, +3.0] (Wilson interval)");
    const bad = html(<Diff value={NaN} lo={1} hi={3} level={0.95} method="Wilson" n={8} />);
    expect(bad).toContain("invalid difference");
    expect(bad).not.toContain("not significant");
    expect(signed(-0.001, 1)).toBe("0.0");
  });

  it("shows every provenance field and flags unrecorded ones", () => {
    const out = html(<Provenance promptSet="benign-v1" tokenPosition="last" hookSite="resid_post" layerNumbering="0-based" n={null} />);
    for (const s of ["benign-v1", "last", "resid_post", "0-based", "not recorded"]) expect(out).toContain(s);
  });
});

it("pairs only representable strengths with a range and keeps external files separate", async () => {
  const { StrengthInput } = await import("./StrengthInput");
  const { FileSelect } = await import("./FileSelect");
  const props = { label: "Tea", onChange: () => {} };
  const strength = (value: string) => html(<StrengthInput {...props} value={value} range={[0, 1]} />);
  expect(strength("0.4")).toContain('type="range"');
  expect(strength("1.5")).not.toContain('type="range"');
  const file = html(<FileSelect {...props} value="" files={[{ name: "tea" }, { name: "invalid", valid: false }]}
    external={{ path: "/external/tea", onChangePath: () => {} }} />);
  expect(file).toContain('value="@other" selected');
  expect(file).not.toContain('value="invalid"');
});
