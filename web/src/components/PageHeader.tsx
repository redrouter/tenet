import { useEffect, useRef } from "react";
import { useLocation } from "react-router";

export function PageHeader({ title, purpose }: { title: string; purpose: string }) {
  const heading = useRef<HTMLHeadingElement>(null);
  const { pathname, search } = useLocation();
  useEffect(() => {
    if (!new URLSearchParams(search).has("job")) heading.current?.focus();
  }, [pathname]);
  return <header className="page-header">
    <h1 ref={heading} tabIndex={-1}>{title}</h1>
    <p>{purpose}</p>
  </header>;
}
