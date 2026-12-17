"""Bounded transport and scheduling regressions, using only benign byte data."""

import asyncio
import threading
import tracemalloc
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException
from starlette.requests import Request

from tenet.app import server
from tenet.app.uploads import CHUNK_SIZE, upload
from tenet.app.workspace import Workspace


def request(chunks, content_type="application/octet-stream"):
    chunks = iter(chunks)

    async def receive():
        try:
            return {"type": "http.request", "body": next(chunks), "more_body": True}
        except StopIteration:
            return {"type": "http.request", "body": b"", "more_body": False}

    return Request({"type": "http", "headers": [(b"content-type", content_type.encode())],
                    "query_string": b"filename=sample.bin"}, receive)


def form(payload, *, extra=b"", encoding=b""):
    return (b'--test-boundary\r\nContent-Disposition: form-data; name="file"; '
            b'filename="sample.bin"\r\n' + encoding + b'\r\n' + payload +
            b'\r\n--test-boundary--\r\n' + extra)


@pytest.mark.parametrize("multipart", [False, True])
def test_exact_bytes_at_every_boundary_split(multipart):
    payload = bytes(range(256)) + b"\r\n--test-boundary!inside\r\n\x00\xff"
    body = form(payload) if multipart else payload
    content_type = 'multipart/form-data; boundary="test-boundary"' if multipart else "text/plain"

    async def check():
        # Single-byte ASGI chunks cover every split of headers and delimiters.
        async with upload(request((body[i:i + 1] for i in range(len(body))), content_type),
                          len(body)) as (name, stream):
            assert name == "sample.bin"
            assert stream.read() == payload
            saved = stream
        assert saved.closed

    asyncio.run(check())


@pytest.mark.parametrize("body", [
    b"missing delimiter", form(b"benign")[:-5], form(b"benign", extra=b"unexpected"),
    form(b"benign", encoding=b"Content-Transfer-Encoding: base64\r\n"),
    form(b"benign").replace(b"name=\"file\"", b"name=\"other\""),
    form(b"benign").replace(b"--test-boundary--", b"--test-boundary\r\n"),
    b"--test-boundary\r\nX: " + b"x" * (20 << 10),
])
def test_malformed_multipart(body):
    async def check():
        with pytest.raises(HTTPException) as exc:
            async with upload(request([body], "multipart/form-data; boundary=test-boundary"),
                              len(body)):
                pytest.fail("Malformed upload accepted")
        assert exc.value.status_code == 422

    asyncio.run(check())


def test_missing_content_length_cap_stops_receiving():
    received = []

    def chunks():
        for _ in range(10):
            received.append(True)
            yield b"x" * CHUNK_SIZE

    async def check():
        with pytest.raises(HTTPException) as exc:
            async with upload(request(chunks()), CHUNK_SIZE):
                pytest.fail("Oversized upload accepted")
        assert exc.value.status_code == 413
        assert len(received) == 2

    asyncio.run(check())


@pytest.mark.parametrize("multipart", [False, True])
def test_spooling_memory_does_not_scale_with_body(multipart):
    size = 16 << 20

    def chunks():
        if multipart:
            yield form(b"").split(b"\r\n\r\n")[0] + b"\r\n\r\n"
        for _ in range(size // CHUNK_SIZE):
            yield b"b" * CHUNK_SIZE
        if multipart:
            yield b"\r\n--test-boundary--\r\n"

    async def check():
        # Warm thread-pool imports before measuring transport allocations.
        async with upload(request([b"warmup"]), 100):
            pass
        tracemalloc.start()
        try:
            content_type = "multipart/form-data; boundary=test-boundary" if multipart else "text/plain"
            async with upload(request(chunks(), content_type), size + 1024) as (_, stream):
                stream.seek(0, 2)
                assert stream.tell() == size
                _, peak = tracemalloc.get_traced_memory()
                assert peak < 2 << 20
        finally:
            tracemalloc.stop()

    asyncio.run(check())


@pytest.mark.parametrize("stage", ["validate", "save", "concept"])
def test_upload_worker_does_not_block_requests_or_job_events(tmp_path, monkeypatch, stage):
    from tenet.app.routes import workspace as routes
    from tenet.app.routes.jobs import events

    entered, release = threading.Event(), threading.Event()
    loop_thread = threading.get_ident()

    def pause(*args, **kwargs):
        assert threading.get_ident() != loop_thread
        entered.set()
        assert release.wait(5), "Test did not release upload worker"
        if stage == "validate":
            return SimpleNamespace(report=SimpleNamespace(raise_for_errors=lambda: None))
        if stage == "save":
            raise ValueError("Benign saving stand-in")
        return {"valid": True}

    monkeypatch.setattr(routes, "check_bytes", pause if stage == "validate" else
                        lambda data: SimpleNamespace(report=SimpleNamespace(raise_for_errors=lambda: None)))
    if stage == "save":
        monkeypatch.setattr(Workspace, "save", pause)
    elif stage == "concept":
        monkeypatch.setattr(Workspace, "import_concept", pause)
    else:
        monkeypatch.setattr(Workspace, "save", lambda *a: (_ for _ in ()).throw(ValueError("stand-in")))

    async def check():
        app = server.create_app(tmp_path / "runs", workspace_dir=tmp_path / "workspace")
        # The actual SSE generator must deliver new job progress while the
        # upload worker is paused. No model or subprocess is needed here.
        job = {"id": "test", "state": "running"}
        app.state.jobs.jobs["test"] = job
        folder = app.state.jobs.folder(job)
        folder.mkdir(parents=True)
        (folder / "events.jsonl").write_text('{"type":"progress","step":1}\n')
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://localhost") as client:
            path = ("/api/concepts/import?name=garden&title=Garden&filename=pairs.csv" if stage == "concept"
                    else "/api/files/upload?name=sample.tenet.safetensors")
            task = asyncio.create_task(client.post(path, content=b"benign"))
            try:
                async with asyncio.timeout(3):
                    while not entered.is_set():
                        await asyncio.sleep(0.01)
                    assert (await client.get("/api/health")).status_code == 200
                    response = await events(Request({"type": "http", "headers": [], "app": app},
                                                    receive=lambda: asyncio.sleep(100)), "test")
                    chunk = await anext(response.body_iterator)
                    assert '"type":"progress"' in chunk
                    await response.body_iterator.aclose()
            finally:
                release.set()
                result = await task
            assert result.status_code == (200 if stage == "concept" else 422)

    asyncio.run(check())


def test_multipart_delimiter_across_parser_chunks():
    async def check():
        for offset in range(-24, 4):
            payload = b"x" * (CHUNK_SIZE + offset)
            body = form(payload)
            async with upload(request([body], "multipart/form-data; boundary=test-boundary"),
                              len(body)) as (_, stream):
                assert stream.read() == payload

    asyncio.run(check())


@pytest.mark.parametrize("failure", ["oversize", "malformed", "disconnect", "consumer"])
def test_temporary_files_closed_on_failure(monkeypatch, failure):
    import tenet.app.uploads as uploads

    original = uploads.tempfile.TemporaryFile
    opened = []

    def temporary():
        result = original()
        opened.append(result)
        return result

    monkeypatch.setattr(uploads.tempfile, "TemporaryFile", temporary)

    def chunks():
        yield b"benign"
        if failure == "disconnect":
            raise RuntimeError("Benign disconnected client")

    async def check():
        content_type = "multipart/form-data; boundary=test" if failure == "malformed" else "text/plain"
        with pytest.raises((HTTPException, RuntimeError)):
            async with upload(request(chunks(), content_type), 1 if failure == "oversize" else 100):
                raise RuntimeError("Benign consumer failure")
        assert opened and all(stream.closed for stream in opened)

    asyncio.run(check())


@pytest.mark.parametrize("multipart", [False, True])
def test_format_payload_cap_is_distinct_from_transport_cap(tmp_path, monkeypatch, multipart):
    from tenet.app.routes import workspace as routes

    monkeypatch.setattr(routes, "MAX_FILE_BYTES", 32)

    def forbidden(data):
        pytest.fail("Oversized artifact reached validation")

    monkeypatch.setattr(routes, "check_bytes", forbidden)

    async def check():
        app = server.create_app(tmp_path / "runs", workspace_dir=tmp_path / "workspace")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://localhost") as client:
            async def chunks():
                yield form(b"x" * 33) if multipart else b"x" * 33
            headers = {"Content-Type": "multipart/form-data; boundary=test-boundary"} if multipart else {}
            response = await client.post("/api/files/upload?name=sample.tenet.safetensors",
                                         content=chunks(), headers=headers)
            assert response.status_code == 413
            assert not app.state.workspace.root.exists()

    asyncio.run(check())
