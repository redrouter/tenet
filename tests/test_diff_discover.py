"""Offline checks for Hub discovery."""

from unittest.mock import patch

import pytest
from huggingface_hub import HfApi, ModelInfo

from tenet.diff.discover import discover


def test_public_metadata_search():
    tags = ["base_model:a", "base_model:merge:a", "base_model:merge:b", "other"]
    first = ModelInfo(id="org/one", tags=tags, gated="manual", downloads=7, likes=2)
    second = ModelInfo(id="org/two", gated=False)
    with patch.object(HfApi, "list_models", return_value=iter([first, second])) as search:
        rows = discover(" org/ ", limit=2)
    options = search.call_args.kwargs
    assert options["token"] is False and options["limit"] == 2
    assert options["search"] == "org/" and options["sort"] == "downloads"
    assert rows[0] == {
        "repo": "org/one",
        "sha": None,
        "likes": 2,
        "downloads": 7,
        "gated": "manual",
        "bases": ["a", "b"],
        "tags": tags,
    }
    assert rows[1]["bases"] == [] and rows[1]["downloads"] is None


@pytest.mark.parametrize(("query", "limit"), [(" ", 4), ("org", 0), ("org", 1.5)])
def test_invalid_search(query, limit):
    with pytest.raises(ValueError):
        discover(query, limit)
