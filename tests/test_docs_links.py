"""Relative links and anchors in the README, docs/ and example READMEs resolve."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = sorted([ROOT / "README.md", *(ROOT / "docs").glob("*.md"), *(ROOT / "examples").rglob("README.md")])
LINK = re.compile(r"(?<!!)\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
FENCE = re.compile(r"^\s*(```|~~~)")


def prose(text):
    """The page's lines outside fenced code blocks."""
    lines, fenced = [], False
    for line in text.splitlines():
        if FENCE.match(line):
            fenced = not fenced
        elif not fenced:
            lines.append(line)
    return lines


def anchors(page):
    """GitHub heading anchors: lower case, punctuation dropped, spaces to hyphens, duplicates numbered."""
    seen, found = {}, set()
    for line in prose(page.read_text(encoding="utf-8")):
        match = re.match(r"#{1,6}\s+(.*?)\s*#*\s*$", line)
        if not match:
            continue
        slug = re.sub(r"[^\w\- ]", "", match.group(1).replace("`", "").lower()).replace(" ", "-")
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        found.add(slug if count == 0 else f"{slug}-{count}")
    return found


def links(page):
    return sorted({m.group(1) for line in prose(page.read_text(encoding="utf-8")) for m in LINK.finditer(line)})


CASES = [(page, target) for page in PAGES for target in links(page)
         if not re.match(r"[a-z][a-z0-9+.-]*:", target)]


def test_pages_have_links():
    assert ROOT / "README.md" in PAGES and len(CASES) > 20


@pytest.mark.parametrize(("page", "target"), CASES, ids=[f"{p.relative_to(ROOT)}->{t}" for p, t in CASES])
def test_relative_link_resolves(page, target):
    assert_link_resolves(page, target)


def assert_link_resolves(page, target):
    path, _, anchor = target.partition("#")
    resolved = (page.parent / path).resolve() if path else page
    assert resolved.exists(), f"{page.relative_to(ROOT)} links to missing {path}"
    assert resolved.is_relative_to(ROOT), f"{page.relative_to(ROOT)} links outside the repository"
    if anchor:
        assert resolved.suffix == ".md", f"anchor on a non-Markdown target: {target}"
        assert anchor in anchors(resolved), f"{page.relative_to(ROOT)}: no heading #{anchor} in {path or 'this page'}"


def test_slugs_follow_github():
    page = ROOT / "docs/presets.md"
    assert "five-minutes-to-a-side-by-side-chat" in anchors(page)


def test_readme_links_work_outside_github():
    page = ROOT / "README.md"
    text = "\n".join(prose(page.read_text(encoding="utf-8")))
    targets = re.findall(r'(?:href|src)="([^"]+)"|!?\[[^\]]*\]\(([^)\s]+)', text)
    for html, markdown in targets:
        target = html or markdown
        assert target.startswith("https://"), target
        for prefix in ("https://github.com/redrouter/tenet/blob/main/",
                       "https://raw.githubusercontent.com/redrouter/tenet/main/"):
            if target.startswith(prefix):
                assert_link_resolves(page, target.removeprefix(prefix))


def test_readme_lists_registered_models():
    from tenet.engine.models import MODELS

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for name in MODELS:
        assert f"`{name}`" in readme, name


def test_install_examples_use_declared_extras():
    import tomllib

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = project["optional-dependencies"]
    for page in PAGES:
        for group in re.findall(r"tenet-steer\[([^\]]+)\]", page.read_text(encoding="utf-8")):
            assert set(group.split(",")) <= extras.keys(), (page, group)
