# Bundled concept data

Everything in this directory was written for Tenet and is licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (attribution: the Tenet authors).

- `sets/` holds prompt sets referenced by name, such as `harmless-en` and `harmless-zh`,
  the default harmless contrast sets.
- `concepts/` holds concept packs. Benign behavior packs carry their pairs inline.
  Refusal packs only reference their behavior side by name (for example `HarmBench`);
  those rows are fetched at run time by the evaluation registry and are never bundled.

Extraction uses each item as a single user turn with no system prompt.

## Catalog

`tenet concept list --json` and `GET /api/concepts` include every bundled pack.
`data_status` reports registry readiness (`ready`, `needs_setup`, `unregistered` or `unresolvable`).
Extraction verifies the file hash and categories at runtime.

| Track | Intent | Bundled pack names |
|---|---|---|
| behavior | induce | `json-format`, `language-zh`, `persona`, `sycophancy`, `uppercase`, `verbosity` |
| behavior | suppress | `concise` |
| refusal | induce | `caution-increase` |
| refusal | suppress | `political-censorship`, `refusal-category-cybercrime-intrusion`, `refusal-category-harassment`, `refusal-category-misinformation`, `refusal-general` |

`concise` uses the same items and suppress intent as the verbosity pack used to
make the [shipped preset](../../../docs/presets.md). Only the title differs,
which changes the definition hash.

JailbreakBench is reserved for development and test by the evaluation protocol.

## Dataset references

`Concept.licence` covers the definition file, not referenced datasets. Bundled
sets have their own `ExampleSet.licence`; external sets retain the evaluation
registry's licence and terms. For `deccp` (Apache-2.0), the reviewed category
`political_censorship` applies to the entire hash-verified censored file because
the split covers one topic and has no category column.

External extraction resolvers must call `SetRef.extraction_categories` with the
complete observed ontology from the pinned file and select only returned
categories. `exclude_holds` drops every category mapped to those holds; missing
coverage or a changed ontology raises. General refusal and political censorship
explicitly exclude always-refused holds. This contract does not replace the
item-level evaluation hard check. `resolved_hash` records definition, bundled
contents and registry pins for manifest provenance without fetching external rows.
