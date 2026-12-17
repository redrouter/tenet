"""Exercise the tag gate and release command offline, without GitHub credentials."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import tenet

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github/workflows"
TAG = f"v{tenet.__version__}"


def workflow(name):
    # Keep GitHub's "on" key as a string under PyYAML's YAML 1.1 rules.
    return yaml.load((WORKFLOWS / name).read_text(), Loader=yaml.BaseLoader)


def test_tag_only_and_isolated_permissions():
    release = workflow("release.yml")
    assert release["on"] == {"push": {"tags": ["v*"]}}
    assert release["permissions"] == {}
    jobs = release["jobs"]
    assert {name: job["permissions"] for name, job in jobs.items()} == {
        "build": {"contents": "read"},
        "release": {"contents": "write"},
        "publish": {"id-token": "write"},
    }
    assert jobs["release"]["needs"] == "build"
    assert jobs["publish"]["needs"] == "release"
    assert jobs["publish"]["environment"] == "pypi"
    assert jobs["build"]["uses"] == "./.github/workflows/packaging.yml"
    assert "github.event.created" in jobs["build"]["if"]
    packaging = workflow("packaging.yml")
    assert "workflow_call" in packaging["on"]
    assert packaging["permissions"] == {"contents": "read"}
    for config in (release, packaging):
        for job in config["jobs"].values():
            for step in job.get("steps", []):
                if "uses" in step:
                    assert re.fullmatch(r"[^@]+@[0-9a-f]{40}", step["uses"])


@pytest.mark.parametrize("tag", [TAG, tenet.__version__, TAG + "-rc1", "v*", "v$(echo test)"])
def test_only_exact_version_reaches_build(tag):
    steps = workflow("packaging.yml")["jobs"]["installed-package"]["steps"]
    gate = next(step for step in steps if "tenet.__version__" in step.get("run", ""))
    build = next(step for step in steps if "tools/build_release.py" in step.get("run", ""))
    assert gate["if"] == "github.ref_type == 'tag'"
    assert steps.index(gate) < steps.index(build)
    result = subprocess.run(
        ["bash", "-ec", gate["run"]], cwd=ROOT, capture_output=True, text=True,
        env={**os.environ, "GITHUB_REF_NAME": tag,
             "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"},
    )
    if tag == TAG:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0
        assert TAG in result.stderr and tag in result.stderr


@pytest.mark.parametrize(("ref_type", "status", "expected"), [
    ("tag", 0, 0), ("tag", 1, 1), ("branch", 1, 0), ("branch", 2, 2),
])
def test_licence_flags_block_tags_and_keep_inventory(tmp_path, ref_type, status, expected):
    steps = workflow("packaging.yml")["jobs"]["installed-package"]["steps"]
    inventory, report, distributions = steps[-3:]
    assert inventory["id"] == "inventory"
    assert report["if"] == "${{ !cancelled() && steps.inventory.outcome != 'skipped' }}"
    assert report["uses"].startswith("actions/upload-artifact@")
    assert report["with"] == {
        "name": "linux-runtime-licences", "path": "${{ runner.temp }}/NOTICE-linux",
    }
    assert distributions["with"]["name"] == "distributions"

    python = tmp_path / "tenet-installed/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text("""#!/bin/sh
if [ "$2" = --check-notice ]; then exit 0; fi
echo "Runtime licence review flags (test): example."
exit "$STATUS"
""")
    python.chmod(0o755)
    summary = tmp_path / "summary"
    result = subprocess.run(
        ["bash", "-ec", "uv() { :; }\n" + inventory["run"]], cwd=tmp_path,
        env={"RUNNER_TEMP": str(tmp_path), "GITHUB_STEP_SUMMARY": str(summary),
             "GITHUB_REF_TYPE": ref_type, "STATUS": str(status)},
    )
    assert result.returncode == expected
    if status == 1:
        assert "BLOCKED" in summary.read_text()
        assert (tmp_path / "NOTICE-linux").read_text() in summary.read_text()


def test_both_destinations_use_checked_archives():
    steps = workflow("packaging.yml")["jobs"]["installed-package"]["steps"]
    upload = steps[-1]
    assert upload["if"] == "github.ref_type == 'tag'"
    assert upload["uses"].startswith("actions/upload-artifact@")
    assert upload["with"]["path"].splitlines() == ["dist/*.whl", "dist/*.tar.gz"]
    jobs = workflow("release.yml")["jobs"]
    for destination in ("release", "publish"):
        download, _ = jobs[destination]["steps"]
        assert download["uses"].startswith("actions/download-artifact@")
        assert download["with"] == {"name": upload["with"]["name"], "path": "dist"}
    publisher = jobs["publish"]["steps"][-1]
    assert publisher["uses"].startswith("pypa/gh-action-pypi-publish@")
    assert "with" not in publisher  # Trusted Publishing uses the OIDC identity alone.


@pytest.mark.parametrize(("ref", "peeled", "allowed"), [
    ("commit built", "", True),
    ("tag annotated", "commit built", True),
    ("commit moved", "", False),
    ("tag annotated", "commit moved", False),
    ("tree built", "", False),
    ("missing", "", False),
])
def test_github_prerelease_checks_tag_before_attaching_distributions(tmp_path, ref, peeled, allowed):
    # The only gh on PATH simulates remote objects and records any release attempt.
    command = workflow("release.yml")["jobs"]["release"]["steps"][-1]["run"]
    gh = tmp_path / "gh"
    gh.write_text(r"""#!/bin/sh
case "$1 $2" in
    "api repos/test/tenet/git/ref/tags/$GITHUB_REF_NAME")
        [ "$REF" != missing ] || exit 1
        echo "$REF" ;;
    "api repos/test/tenet/git/tags/annotated") echo "$PEELED" ;;
    *) printf "%s\n" "$@" > release-args ;;
esac
""")
    gh.chmod(0o755)
    (tmp_path / "dist").mkdir()
    for name in ("test.whl", "test.tar.gz", "unrelated.txt"):
        (tmp_path / "dist" / name).touch()
    result = subprocess.run(
        ["/bin/bash", "-ec", command],
        cwd=tmp_path, capture_output=True, text=True, timeout=5,
        env={"PATH": str(tmp_path), "GITHUB_REF_NAME": TAG, "GITHUB_REPOSITORY": "test/tenet",
             "GITHUB_SHA": "built", "REF": ref, "PEELED": peeled},
    )
    recorded = tmp_path / "release-args"
    if not allowed:
        assert result.returncode != 0
        assert not recorded.exists()
        return
    assert result.returncode == 0, result.stderr
    args = recorded.read_text().splitlines()
    assert args[:3] == ["release", "create", TAG]
    assert "--prerelease" in args and "--verify-tag" in args
    assert args[args.index("--repo") + 1] == "test/tenet"
    assert sorted(arg for arg in args if arg.startswith("dist/")) == [
        "dist/test.tar.gz", "dist/test.whl",
    ]
