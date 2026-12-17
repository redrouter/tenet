import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";

type Props = { label: string; text: string; docs?: { href: string; label: string }; standalone?: boolean };

export function InfoTip({ standalone, ...props }: Props) {
  if (standalone) {
    const { text, docs } = props;
    return <span className="muted">{text}{docs && <> <a href={docs.href}>{docs.label}</a></>}</span>;
  }
  return <InteractiveInfoTip {...props} />;
}

function InteractiveInfoTip({ label, text, docs }: Omit<Props, "standalone">) {
  const id = useId();
  const container = useRef<HTMLSpanElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const panel = useRef<HTMLSpanElement>(null);
  const returningFocus = useRef(false);
  const [open, setOpen] = useState(false);

  useLayoutEffect(() => {
    if (!open || !button.current || !panel.current?.showPopover) return;
    // Lift help out of clipping containers such as scrollable tables.
    panel.current.setAttribute("popover", "manual");
    panel.current.showPopover({ source: button.current });
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const dismissOutside = (event: PointerEvent) => {
      if (!container.current?.contains(event.target as Node)) setOpen(false);
    };
    const dismissOnEscape = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented) return;
      event.preventDefault();
      returningFocus.current = true;
      button.current?.focus();
      returningFocus.current = false;
      setOpen(false);
    };
    document.addEventListener("pointerdown", dismissOutside);
    document.addEventListener("keydown", dismissOnEscape);
    return () => {
      document.removeEventListener("pointerdown", dismissOutside);
      document.removeEventListener("keydown", dismissOnEscape);
    };
  }, [open]);

  return <span className="info-tip" ref={container} onBlur={(event) => {
    if (!event.currentTarget.contains(event.relatedTarget)) setOpen(false);
  }}>
    <button ref={button} type="button" aria-label={label} aria-expanded={open} aria-controls={open ? id : undefined}
      aria-describedby={open ? `${id}-text` : undefined} onFocus={() => { if (!returningFocus.current) setOpen(true); }}
      onClick={() => setOpen(true)}>i</button>
    {open && <span className="info-tip-panel" id={id} ref={panel}>
      <span id={`${id}-text`}>{text}</span>
      {docs && <a href={docs.href} target="_blank" rel="noreferrer">{docs.label}</a>}
    </span>}
  </span>;
}
