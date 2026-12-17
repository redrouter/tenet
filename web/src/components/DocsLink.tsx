import { DOCS_BASE, docs, type DocsTopic } from "../docs";
import { InfoTip } from "./InfoTip";

const explanations: Record<DocsTopic, string> = {
  concepts: "A concept contains examples of the behavior you want and examples to compare it with.",
  recovery: "Recovery compares two local model snapshots to make a steering file from the changes.",
  operation: "An operation tells Tenet what to change inside the model, and where to change it.",
  inspection: "Inspection measures what changes inside the model and on its first reply token.",
  strength: "Strength scales the effect of a steering file. 1× uses the file’s saved setting.",
  evaluation: "A preset selects the tests that measure the effects of a steering file.",
  "ship rule": "The ship rule checks whether the measured changes meet the release criteria.",
  distillation: "Distillation trains an adapter to imitate replies from a model using steering files.",
  "base binding": "Base binding identifies the exact model and revision a steering file belongs to.",
  parity: "Parity measures how closely the exported file matches the original behavior in another runtime.",
  "registered names": "A registered name identifies a variant available for chat on this server.",
  "paired intervals": "Paired intervals show uncertainty in the difference between results on the same examples.",
};

export function DocsLink({ topic, standalone = false }: { topic: DocsTopic; standalone?: boolean }) {
  return <InfoTip label={`Info about ${topic}`} text={explanations[topic]} standalone={standalone}
    docs={{ href: DOCS_BASE + docs[topic], label: `Read about ${topic}` }} />;
}
