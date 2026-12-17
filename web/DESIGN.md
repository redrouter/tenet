# Tenet local UI

`src/v2/v2.css` styles the shell and main pages. `src/styles.css` defines tokens and shared primitives. Use native HTML. Reuse a primitive before adding CSS.

## Tokens

- Use `--bg` for the page, `--panel` for the nav and control surfaces, `--sunk` for code and logs, `--line` for rules, `--fg` for text and `--muted` for secondary text.
- Use `--accent` for links, focus, selection and the primary action. Use the neutral, success, warning and error token pairs for status badges. Always write the state in text.
- Each color has one light and one dark value in `light-dark()`. Settings controls the document color scheme. Never define page palettes.
- Use `--sans` for UI and `--mono` for code, numbers, IDs, digests and logs. Wrap mixed-in technical values in `code` or `.mono`.
- Use `--small` (14px) for status, metadata and code blocks, `--body` (16px) for controls and body text, `--section` (20px) for section headings and `--heading` (28px) for the page title.
- Use `--s1/2/3/4/6/8` (4/8/12/16/24/32px respectively) for padding, margins and gaps. Borders are 1px solid `--line`. Reuse each primitive's corner radius and preserve the visible focus outline.

## Layout

- Keep **Create**, **Try** and **Library** in the top bar. The status link opens **Compute** and shows **Set up compute** before loading. Start on Compute when idle and Create when the engine is ready or busy.
- Use **Compute** to load, switch or unload the base model. **Create** builds a steering file from a behavior. **Try** picks up new files linked from Create or Library and compares replies. **More comparison options** opens **Compare in detail**. **Library** lists saved files.
- Show the live job count on **Activity**, which opens a drawer. Keep the other tools in **Advanced**. Use the menu labels as page titles.
- Give each page one `h1` and a short purpose line. Use `.page-head` on main pages and `PageHeader` for advanced pages. Group steps in sections and keep comparisons in tables.
- Keep controls and feedback in document flow and use native `details > summary` for long secondary information. Use an `InfoTip` popover for brief help beside a technical label.
- Keep the disclosure chevron visible in forced colors, open and closed. The browser check in `npm test` uses installed Google Chrome through Playwright to compare the rendered summary with and without its chevron.
- Compare in detail captions mention underlining only when a highlighted span contains visible text. For deletions and whitespace-only highlights, use `Differs from <reference>`.

## Primitives

| Use | Markup |
| --- | --- |
| Form and field | `form.form` or `div.form` with a wrapping `label.form-row` for each control. Label above input. Put checkbox and label on the same line. |
| Text, choice, multiline | `input.input`, `select.select`, `textarea.textarea`. Native elements receive the same styles without classes. |
| Actions | `button.button` (default), `button.primary` for the main submit, at most one primary per form. Use `.actions` for adjacent actions. |
| Table | `div.table-wrap > table.table` with header cells. Allow horizontal scrolling within the wrapper. |
| Chip | `Chip` for compact metadata such as the model, device or steering variant count. Use `span.chip` for monospaced identifiers such as licence codes. |
| Key/value list | `dl.kv > div > dt + dd`. Use `Provenance` for measured data sources. |
| Tabs | `div.tabs[role=tablist]` with text buttons, `role=tab` and `aria-selected`. Only the active tab has an underline. |
| Status badge | `StatusBadge` with a short text label and a neutral, success, warning or error tone. Use badges to communicate state without relying on color alone. |
| Inline feedback | `p.status`, `p.error` or `p.empty`. Write the reason beside the action. Use `.muted` for supplementary text. |
| Empty state | `EmptyState` for a short message and one primary link or button that helps the user continue. |
| Command and log | Place Copy command beside its action. A closed native Command disclosure shows the exact selectable CLI line or API request. Show copy feedback inline. Use pre.log for output and keep line breaks. |
| Copyable value | Show the name with a Copy button and a closed Full value disclosure. If copying fails, open it and focus a labelled read-only field with the full value selected. |
| Comparison controls | Use native radios in a labelled fieldset for short choices. A strength multiplier may pair a native range with an exact number input. Comparison tables scroll in their wrapper and keep their column headers at narrow widths. |
| Job | `JobStatus job={job}` renders the state, elapsed time, recorded exit code, native `progress.progress` and an inline Log toggle. **Activity** shows live and recent jobs with Cancel and Details. **Advanced → Run history** has the full list, Cancel, Requeue and Result. |
| Info tip | Place a labelled `InfoTip` button immediately after the technical label. The popover opens on focus or click, can include a docs link, and closes when focus leaves or the user clicks outside. Escape closes it and returns focus to the trigger. Use `DocsLink` for a topic with a standard explanation and docs destination. |

## Copy

- Lead with the main action and fill in known defaults. Link directly to the next step when a result is ready.
- Use the same plain label for the same thing throughout the app. Aim for three words or fewer.
- Use the route purpose line for orientation. Keep field help brief and place optional explanations in an info tip. Give empty states one short message and errors one actionable line.
- Keep units, intervals, sample sizes, provenance, missing-measurement labels and copyable commands.
- For Prompt grid results, count successful and failed requests as processed. List failures and stopped requests separately and keep the totals with the submitted grid.

## Exclusions

- Use `InfoTip` for help. Keep task feedback in the page flow.
- No hover-only information, chart hover readouts, custom tooltips or tooltip-only HTML/SVG titles. Show exact values, intervals, units, methods and full IDs inline or in an in-flow data table.
- Use chips for metadata, badges for state and a subtle shadow on the info tip panel. Avoid decorative icons, gradients and motion. Distinguish chart series with labels, line patterns and neutral/accent marks.

## Tune

Use the recorded `x-requested` point and score for the target tile. Show whether the sweep reached the target, keeping the file’s retained strength visible on a miss. Maximum safe strength has no score target. Without a recorded request, keep the existing calibration summary and omit the outcome badge because the available targets alone cannot identify the requested one.
