"""Disk-backed uploads with bounded parsing of one multipart file field.

The HTTP body cap includes multipart overhead. Parsing and disk work run in the
thread pool; no transfer decoding or newline normalization changes file bytes.
"""

import re
import tempfile
from contextlib import asynccontextmanager

from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool

CHUNK_SIZE = 64 << 10
HEADER_LIMIT = 16 << 10


def invalid():
    return HTTPException(422, "Expected one named multipart file field")


def parameters(value):
    """Parse a MIME token and parameters, rejecting ambiguous or malformed headers."""
    head, _, tail = value.partition(";")
    params = {}
    while tail.strip():
        match = re.fullmatch(r'\s*([\w-]+)\s*=\s*(?:"((?:[^"\\\r\n]|\\.)*)"|([^;\s]+))\s*(?:;(.*))?', tail)
        if not match:
            raise invalid()
        key, quoted, token, tail = match.groups()
        key = key.lower()
        if key in params:
            raise invalid()
        params[key] = re.sub(r"\\(.)", r"\1", quoted) if quoted is not None else token
        tail = tail or ""
    return head.strip().lower(), params


def multipart(source, target, content_type):
    _, params = parameters(content_type)
    boundary = params.get("boundary", "")
    if not re.fullmatch(r"[\x20-\x7e]{1,70}", boundary) or boundary.endswith(" "):
        raise invalid()
    delimiter = b"\r\n--" + boundary.encode("ascii")
    if source.readline(HEADER_LIMIT + 1) != b"--" + boundary.encode("ascii") + b"\r\n":
        raise invalid()
    headers, used = {}, 0
    while True:
        line = source.readline(HEADER_LIMIT + 1)
        used += len(line)
        if used > HEADER_LIMIT or not line.endswith(b"\r\n"):
            raise invalid()
        if line == b"\r\n":
            break
        key, sep, value = line[:-2].partition(b":")
        key = key.lower()
        if not sep or key in headers:
            raise invalid()
        headers[key] = value.strip().decode("latin-1")
    disposition, fields = parameters(headers.get(b"content-disposition", ""))
    if disposition != "form-data" or fields.get("name") != "file" or not fields.get("filename"):
        raise invalid()
    # Encodings belong to the artifact, never to the multipart transport.
    if b"content-transfer-encoding" in headers:
        raise invalid()
    pending = b""
    while chunk := source.read(CHUNK_SIZE):
        pending += chunk
        while (position := pending.find(delimiter)) >= 0:
            end = position + len(delimiter)
            if len(pending) < end + 2:
                break
            suffix = pending[end:end + 2]
            if suffix in {b"--", b"\r\n"}:
                target.write(pending[:position])
                # Exactly one field, with no epilogue. Read at most three more
                # bytes so even malformed trailing input stays bounded.
                tail = pending[end + 2:] + source.read(3)
                if suffix != b"--" or tail not in {b"", b"\r\n"}:
                    raise invalid()
                target.seek(0)
                return fields["filename"]
            # A boundary-like sequence inside binary content is ordinary data.
            target.write(pending[:position + 1])
            pending = pending[position + 1:]
        keep = len(delimiter) + 2
        if len(pending) > keep:
            target.write(pending[:-keep])
            pending = pending[-keep:]
    raise invalid()


@asynccontextmanager
async def upload(request, limit):
    """Spool before parsing, enforcing the cap before writing each ASGI chunk."""
    source = await run_in_threadpool(tempfile.TemporaryFile)
    target = None
    try:
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > limit:
                raise HTTPException(413, "Upload too large")
            # An ASGI server can supply a large chunk. Slice views, not copies.
            for start in range(0, len(chunk), CHUNK_SIZE):
                await run_in_threadpool(source.write, memoryview(chunk)[start:start + CHUNK_SIZE])
        await run_in_threadpool(source.seek, 0)
        content_type = request.headers.get("content-type", "")
        if content_type.lower().startswith("multipart/form-data"):
            target = await run_in_threadpool(tempfile.TemporaryFile)
            filename = await run_in_threadpool(multipart, source, target, content_type)
            yield filename, target
        else:
            filename = request.query_params.get("filename") or request.query_params.get("name")
            yield filename, source

    finally:
        if target is not None:
            await run_in_threadpool(target.close)
        await run_in_threadpool(source.close)
