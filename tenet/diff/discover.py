"""Public Hugging Face model discovery. No weight files or remote code needed."""

from huggingface_hub import HfApi


def discover(query: str, limit: int = 100) -> list[dict]:
    """Return name matches in Hub download order, including gated repositories.

    Bases are declarations from Hub tags, not verified checkpoint ancestry.
    The Hub iterator follows pagination up to the requested limit.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("provide a nonempty model search query")
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive integer")
    models = HfApi().list_models(
        search=query.strip(),
        limit=limit,
        sort="downloads",
        expand=["sha", "likes", "downloads", "gated", "tags"],
        token=False,
    )
    records = []
    for model in models:
        tags = model.tags or []
        # A single parent may be tagged both directly and with a relation
        # (for example base_model:quantized:ORG/REPO).
        bases = {tag.rsplit(":", 1)[-1] for tag in tags if tag.startswith("base_model:")}
        records.append(
            {
                "repo": model.id,
                "sha": model.sha,
                "likes": model.likes,
                "downloads": model.downloads,
                "gated": model.gated,
                "bases": sorted(bases - {""}),
                "tags": tags,
            }
        )
    return records
