# Weight atlas

Serve this directory at a static origin. Place a generated `study.json`
and `reports.zip` beside the assets. Keep release data outside the source tree.

The study object holds a date, total discovery count (`found`), `families`,
a `catalog` of pinned candidate repositories and optional follow-up `checks`.
Each family includes a pinned base, aggregate counts, release rows and
pairwise scores. The separate download contains versioned scan reports.
Links use Hugging Face repository IDs. No external scripts or API keys are needed.

Use the family selector to check sample sizes, inspect individual heatmap
cells with a mouse or keyboard, and compare the matching file groups in the
catalog. Test search, pagination and filters at desktop and mobile widths.
