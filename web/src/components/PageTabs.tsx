import { useId, type ReactNode } from "react";

export function PageTabs<T extends string>({ label, items, value, onChange, children }: {
  label: string; items: readonly { id: T; label: string }[]; value: T; onChange(id: T): void; children: ReactNode;
}) {
  const prefix = useId();
  return <>
    <div className="tabs" role="tablist" aria-label={label}>{items.map(({ id, label: title }, i) =>
      <button type="button" role="tab" key={id} id={prefix + id} aria-selected={id === value} tabIndex={id === value ? 0 : -1}
        aria-controls={prefix + "-panel-" + id} onClick={() => onChange(id)} onKeyDown={(e) => {
          const index = { Home: 0, End: items.length - 1, ArrowRight: (i + 1) % items.length,
            ArrowLeft: (i + items.length - 1) % items.length }[e.key];
          const next = index === undefined ? undefined : items[index];
          if (next) {
            e.preventDefault();
            document.getElementById(prefix + next.id)?.focus();
            onChange(next.id);
          }
        }}>{title}</button>)}</div>
    {items.map(({ id }) => <div role="tabpanel" key={id} hidden={value !== id} tabIndex={0}
      id={prefix + "-panel-" + id} aria-labelledby={prefix + id}>{value === id && children}</div>)}
  </>;
}
