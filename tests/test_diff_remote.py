"""Offline tests for pinned remote weight access."""

import json
from io import BytesIO

import pytest

from tenet.diff import remote


@pytest.mark.parametrize("indexed", [False, True])
def test_remote(monkeypatch, indexed):
    sha = "1" * 40
    shard = "model.safetensors"
    h = json.dumps({"t": {"data_offsets": [0, 4], "dtype": "F16", "shape": [2]}}).encode()
    data = len(h).to_bytes(8, "little") + h + b"abcd"
    files = [{"rfilename": shard, "size": len(data), "lfs": {"sha256": "2" * 64}}]
    if indexed:
        files.append({"rfilename": remote._INDEX})
    calls = []

    def get(url, start=None, length=None, total=None):
        calls.append(url)
        if "/api/models/" in url:
            return json.dumps({"sha": sha, "siblings": files}).encode()
        assert f"/resolve/{sha}/" in url
        if url.endswith(remote._INDEX):
            return json.dumps({"weight_map": {"t": shard}}).encode()
        assert total == len(data)
        return data[start : start + length]

    monkeypatch.setattr(remote, "_get", get)
    m = remote.RemoteModel("org/test")
    assert list(m.names()) == ["t"]
    assert m.files == {shard: "2" * 64}
    assert m.shard("t") == shard
    if indexed:
        assert len(calls) == 2  # No shard requests before info().
    assert m.info("t") == remote.TensorInfo(shard, (2,), "F16", 8 + len(h), 4)
    before = m.bytes_read
    assert m.read("t", 1, 2) == b"bc"
    assert m.read("t", 3) == b"d"
    assert m.read("t", 4) == b""
    assert m.bytes_read == before + 3
    with pytest.raises(ValueError, match="outside tensor"):
        m.read("t", 3, 2)
    with pytest.raises(ValueError, match="mismatched"):
        remote.RemoteModel("org/test", "3" * 40)


@pytest.mark.parametrize(
    "status,span,body",
    [(200, None, b"abc"), (206, "bytes 0-1/3", b"ab"), (206, "bytes 1-2/3", b"b")],
)
def test_bad_ranges(monkeypatch, status, span, body):
    def open_range(request, timeout):
        assert request.headers["Range"] == "bytes=1-2"
        stream = BytesIO(body)
        stream.status = status
        stream.headers = {"Content-Range": span}
        return stream

    monkeypatch.setattr(remote, "urlopen", open_range)
    with pytest.raises(ValueError):
        remote._get("https://example.invalid/test", 1, 2, 3)
