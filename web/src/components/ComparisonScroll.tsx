import { useEffect, useId, useLayoutEffect, useRef, useState, type ReactNode } from "react";

function revealColumn(region: HTMLDivElement | null, index: number) {
  const headers = region?.querySelector("thead tr")?.children;
  const reference = headers?.[0];
  const column = headers?.[index];
  if (!region || !reference || !column || region.scrollWidth <= region.clientWidth) return;

  const bounds = region.getBoundingClientRect();
  const target = column.getBoundingClientRect();
  const start = getComputedStyle(reference).position === "sticky" ? reference.getBoundingClientRect().right : bounds.left;
  const end = bounds.left + region.clientWidth;
  region.scrollLeft += target.left < start ? target.left - start : Math.max(0, target.right - end);
}

export function ComparisonScroll({ label, columns, revealIndex, children }: {
  label: string; columns: string[]; revealIndex?: number | undefined; children: ReactNode;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const hint = useId();
  const [overflows, setOverflows] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const measure = () => setOverflows(el.scrollWidth > el.clientWidth);
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(el);
    if (el.firstElementChild) observer.observe(el.firstElementChild);
    return () => observer.disconnect();
  }, []);

  useLayoutEffect(() => {
    if (revealIndex !== undefined) revealColumn(ref.current, revealIndex);
  }, [revealIndex]);

  return <div>
    {overflows && <div className="actions">
      <p className="status" id={hint}>Scroll to see all variants</p>
      <label>Show comparison{" "}<select aria-label={`Show comparison in ${label}`} value="" onChange={(e) => {
        if (e.target.value) revealColumn(ref.current, Number(e.target.value));
      }}>
        <option value="" disabled>Choose a variant</option>
        {columns.slice(1).map((name, i) => <option key={i} value={i + 1}>
          {columns.indexOf(name) === columns.lastIndexOf(name) ? name : `${name} (${i + 2})`}
        </option>)}
      </select></label>
    </div>}
    <div className="table-wrap" ref={ref} role="region" aria-label={label}
      aria-describedby={overflows ? hint : undefined} tabIndex={overflows ? 0 : undefined}>{children}</div>
  </div>;
}
