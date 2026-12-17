"""Optional read semantics are critical behavior; old containers stay byte-identical."""

import json
from pathlib import Path

import pytest

from tenet.format import TenetFormatError, canonicalize, read_file, to_bytes, write_file
from tenet.format.audit import audit_file
from tests.format.format_helpers import full, rewrite


def test_read_is_digested_and_audited(tmp_path):
    manifest, tensors = full()
    _, old = to_bytes(manifest, tensors)
    manifest["gates"][0]["read"] = "unsteered_prompt"
    path = tmp_path / "read.tenet.safetensors"
    new = write_file(path, manifest, tensors)
    assert new.behavior_digest != old.behavior_digest
    assert new.content_digest != old.content_digest
    assert new.tensor_digest == old.tensor_digest
    assert read_file(path).manifest.spec_version == "0.1"
    assert audit_file(path).data["gates"][0]["read"] == "unsteered_prompt"
    assert "unsteered_prompt" in audit_file(path).to_text()


def test_read_tampering_is_rejected(tmp_path):
    manifest, tensors = full()
    path = tmp_path / "read.tenet.safetensors"
    write_file(path, manifest, tensors)

    def change(metadata, tensors):
        obj = json.loads(metadata["tenet"])
        obj["gates"][0]["read"] = "unsteered_prompt"
        metadata["tenet"] = canonicalize(obj).decode()

    rewrite(path, change)
    with pytest.raises(TenetFormatError, match="digest_mismatch"):
        read_file(path)


@pytest.mark.parametrize("changes", [
    {"latch": "per_token"}, {"reduce": {"over": "running", "fn": "mean"}},
    {"read": "unknown"},
])
def test_invalid_read_is_refused(changes):
    manifest, tensors = full()
    manifest["gates"][0]["read"] = "unsteered_prompt"
    manifest["gates"][0].update(changes)
    with pytest.raises(TenetFormatError):
        to_bytes(manifest, tensors)


@pytest.mark.parametrize("path", sorted((Path(__file__).resolve().parents[2] / "tenet/format/examples").glob("*.tenet.safetensors")))
def test_preexisting_files_keep_bytes_and_digests(path):
    original = path.read_bytes()
    file = read_file(path)  # verifies the digests recorded by the old writer
    assert all("read" not in g.model_dump() for g in file.manifest.gates)
    serialized, digests = to_bytes(file.manifest, {k: file.tensor(k) for k in file.raw})
    assert serialized == original
    assert digests == file.digests
