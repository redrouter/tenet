import type { ReactNode } from "react";
import { Link } from "react-router";

type Action = { label: string } & ({ href: string } | { to: string } | { onClick: () => void });

export function EmptyState({ message, action, children }: { message: string; action: Action; children?: ReactNode }) {
  return <div className="empty-state">
    <p>{message}</p>
    {"to" in action ? <Link className="button primary" to={action.to}>{action.label}</Link>
      : "href" in action ? <a className="button primary" href={action.href}>{action.label}</a>
        : <button className="primary" type="button" onClick={action.onClick}>{action.label}</button>}
    {children}
  </div>;
}
