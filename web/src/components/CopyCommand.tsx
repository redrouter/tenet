import { useRef, useState } from "react";

/** Quote one argument for a POSIX shell. */
export const shellQuote = (arg: string) => (/^[\w@%+=:,./-]+$/.test(arg) ? arg : `'${arg.replace(/'/g, `'"'"'`)}'`);

/** The exact `tenet ...` line for arguments that follow `tenet`. */
export const formatCommand = (argv: readonly string[]) => ["tenet", ...argv.map(shellQuote)].join(" ");

export type CopyStatus = "idle" | "copied" | "failed";

export async function copyText(text: string, clipboard: Pick<Clipboard, "writeText"> | undefined): Promise<CopyStatus> {
  try {
    if (!clipboard) return "failed";
    await clipboard.writeText(text);
    return "copied";
  } catch {
    return "failed";
  }
}

type Line = { label?: string; text: string };
type Props = ({ argv: readonly string[] } | { lines: readonly Line[] }) & {
  disabled?: boolean; buttonLabel?: string; primary?: boolean;
};

export function CopyCommand(props: Props) {
  const lines = "argv" in props ? (props.argv.length ? [{ text: formatCommand(props.argv) }] : []) : props.lines;
  return <Command key={JSON.stringify([lines, props.disabled])} lines={lines} disabled={!!props.disabled}
    buttonLabel={props.buttonLabel ?? "Copy command"} primary={!!props.primary} />;
}

function Command({ lines, disabled, buttonLabel, primary }: {
  lines: readonly Line[]; disabled: boolean; buttonLabel: string; primary: boolean;
}) {
  const [status, setStatus] = useState<CopyStatus>("idle");
  const details = useRef<HTMLDetailsElement>(null);
  const output = useRef<HTMLDivElement>(null);
  const copy = async () => {
    const result = await copyText(lines.map((l) => l.text).join("\n"), globalThis.navigator?.clipboard);
    setStatus(result);
    if (result === "failed" && details.current && output.current) {
      details.current.open = true;
      output.current.focus();
    }
  };
  return <div className="copy-command">
    <button className={primary ? "primary" : undefined} type="button" disabled={disabled || !lines.length} onClick={copy}>{buttonLabel}</button>
    <span role="status">{status === "copied" ? "Copied" : status === "failed" ? "Select the command to copy." : ""}</span>
    {!!lines.length && <details ref={details}><summary>Command</summary>
      <div ref={output} tabIndex={-1}>{lines.map((line, i) => <div key={i}>{line.label && <span>{line.label}</span>}<code>{line.text}</code></div>)}</div>
    </details>}
  </div>;
}
