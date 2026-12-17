import { lazy, type ComponentType } from "react";
import { ConceptPage } from "./Concept/ConceptPage";
import { Distill } from "./Distill/Distill";
import { Export } from "./Export/Export";
import { ExtractPage } from "./Extract/ExtractPage";
import { Leaderboard } from "./Leaderboard/Leaderboard";
import { Runs } from "./Runs";
import { Settings } from "./Settings";
import { TunePage } from "./Tune/TunePage";

export const NAV_GROUPS = [
  { label: "Try it", pages: ["Workbench"] },
  { label: "Create and test", pages: ["Concept", "Extract", "Inspect", "Tune", "Evaluate"] },
  { label: "Advanced tools", pages: ["Distill", "Export"] },
  { label: "Workspace", pages: ["Runs", "Leaderboard", "Settings"] },
] as const;

export const PURPOSES = {
  Workbench: "Compare replies from the same model with and without steering files.",
  Concept: "Choose a behavior or import examples of your own.",
  Extract: "Create a steering file from examples or model checkpoints.",
  Inspect: "See which layers a steering file affects and how it changes the model’s first token.",
  Tune: "Adjust how strongly a steering file changes the model’s replies.",
  Evaluate: "Measure how a steering file changes replies across a set of tests.",
  Distill: "Train an adapter to imitate the effects of steering files.",
  Export: "Convert steering files between formats for different tools.",
  Runs: "Track active runs and open past results.",
  Leaderboard: "Compare recorded results for models and steering methods.",
  Settings: "Check the server and its devices, set an API token, or change the theme.",
} satisfies Record<typeof NAV_GROUPS[number]["pages"][number], string>;

export const pathOf = (title: string) => `/${title.toLowerCase()}`;

/** Built pages by title; titles without one show "not built". */
export const PAGES: Record<string, ComponentType> = {
  Workbench: lazy(() => import("./Workbench")),
  Concept: ConceptPage,
  Extract: ExtractPage,
  Inspect: lazy(() => import("./Inspect")),
  Tune: TunePage,
  Evaluate: lazy(() => import("./Evaluate/EvaluatePage").then((m) => ({ default: m.EvaluatePage }))),
  Distill,
  Export,
  Runs,
  Leaderboard,
  Settings,
};
