"""Guard: tracked text files must not carry a named user's home-directory path."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HOME_PATH = re.compile(r"/(?:Users|home)/([A-Za-z0-9._-]+)/")
# The Docker container account and placeholder names.
ALLOWED = {"tenet", "user", "username", "you", "me", "name", "example"}


def find_private_paths(lines: list[str]) -> list[int]:
    """Return 1-based line numbers holding a home path for a non-allowed user."""
    return [
        number
        for number, line in enumerate(lines, 1)
        if any(m.group(1).lower() not in ALLOWED for m in HOME_PATH.finditer(line))
    ]


def test_detector_flags_named_users_only():
    u, h = "/Users/", "/home/"
    lines = [u + "alice/src/x", h + "ubuntu/runs", h + "bob/.cache", "/home/<name>/", "/home/tenet/"]
    assert find_private_paths(lines) == [1, 2, 3]


def test_tracked_files_have_no_private_home_paths():
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    hits = []
    for rel in out.decode().split("\0"):
        if not rel or rel.startswith("sealed/"):
            continue
        try:
            data = (ROOT / rel).read_bytes()
        except OSError:
            continue
        if b"\0" in data or (b"/Users/" not in data and b"/home/" not in data):
            continue
        lines = data.decode("utf-8", errors="replace").splitlines()
        hits += [f"{rel}:{n}" for n in find_private_paths(lines)]
    assert not hits, "private home-directory path in: " + ", ".join(hits)
