export const DOCS_BASE = "https://docs.redrouter.org/tenet";

export const docs = {
  concepts: "/concepts",
  recovery: "/extract",
  operation: "/glossary#operation",
  inspection: "/inspect",
  strength: "/tune",
  evaluation: "/evaluate",
  "ship rule": "/glossary#ship-rule",
  distillation: "/distill",
  "base binding": "/glossary#base-binding",
  parity: "/glossary#parity",
  "registered names": "/workbench",
  "paired intervals": "/glossary#paired-interval",
} as const;

export type DocsTopic = keyof typeof docs;
