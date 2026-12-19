"""Capture complete inference bodies without JSON normalization or stream parsing.

Supply HTTP entity bytes after transfer framing, not headers, credentials or a
parsed response. One bounded, closed trace occupies one ordinary record slot.
The token column contains literal pool bytes, not training or inference IDs.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass

from ._records import RunStatus
from .errors import IntegrityError, _chk
from .types import StepInput, StepRole, TokenizerSpec, format_run_id, parse_run_id_u128

_SPEC = TokenizerSpec.standard("capture-byte-pool-v1", 256)
# These are split hints, not a parser. Even boundaries inside strings and
# invalid UTF-8 are reversible because the index refers to literal bytes.
_BOUNDARY = re.compile(rb'\},\s*(?=\{)|\],\s*(?=")|\n\n')
_LIMIT = 64 << 20
_MAX_TRACE = 256 << 20


@dataclass(frozen=True)
class Span:
    endpoint: str
    start_ns: int
    end_ns: int
    request: bytes
    response: bytes
    status: int


def _store(body, pool, known, split):
    ranges = []
    start = 0

    def emit(end):
        nonlocal start
        part = body[start:end]
        start = end
        if not part:
            return
        pos = known.get(part)
        if pos is None:
            pos = len(pool)
            pool.extend(part)
            known[part] = pos
        if ranges and sum(ranges[-1]) == pos:
            ranges[-1][1] += len(part)
        else:
            ranges.append([pos, len(part)])

    if split:
        for match in _BOUNDARY.finditer(body):
            if match.end() - start >= 128:
                emit(match.end())
    emit(len(body))
    return [len(body), hashlib.sha256(body).hexdigest(), ranges]


def _valid(endpoint, start, end, status):
    return (
        type(endpoint) is str
        and endpoint.startswith("/")
        and not any(c in endpoint for c in "?#\r\n")
        and type(start) is int
        and type(end) is int
        and 0 <= start <= end < 2**64
        and type(status) is int
        and 100 <= status <= 599
    )


def capture(client, prefix, spans, *, run_id=None):
    """Publish a bounded trace atomically. Retry with the same run ID and inputs.

    Each body is limited to 64 MiB. The trace must fit a single record and
    the HTTP request limit. Byte tokens are non-trainable, one per pool byte.
    """
    pool = bytearray()
    known = {}
    calls = []
    total = 0
    for span in spans:
        fields = [span.endpoint, span.start_ns, span.end_ns, span.status]
        _chk(_valid(*fields), "Invalid span metadata")
        _chk(type(span.request) is bytes and type(span.response) is bytes, "Expected exact request and response bytes")
        _chk(0 < len(span.request) <= _LIMIT and len(span.response) <= _LIMIT, "Invalid span length")
        total += len(span.request) + len(span.response)
        _chk(total <= _MAX_TRACE, "Trace expands beyond 256 MiB")
        req = _store(span.request, pool, known, True)
        resp = _store(span.response, pool, known, False)
        _chk(len(pool) <= _LIMIT, "Trace literal pool too large")
        calls.append([*fields, req, resp])
    _chk(calls, "Expected a nonempty trace")
    step = StepInput(StepRole.ENVIRONMENT, list(pool), timestamp_ns=calls[0][1], attributes={"calls_v1": calls})
    return client.create_run(
        prefix,
        "wire",
        _SPEC,
        run_id=run_id,
        dataset="inference-spans",
        status=RunStatus.SUCCEEDED,
        initial_steps=[step],
    )


def _body(pool, index):
    size, digest, ranges = index
    _chk(type(size) is int and 0 <= size <= _LIMIT and type(ranges) is list, "Invalid body length", IntegrityError)
    out = bytearray()
    for pos, n in ranges:
        valid = type(pos) is int and type(n) is int and 0 <= pos and 0 < n <= size - len(out) and pos + n <= len(pool)
        _chk(valid, "Invalid body range", IntegrityError)
        out.extend(pool[pos : pos + n])
    _chk(len(out) == size and hashlib.sha256(out).hexdigest() == digest, "Body digest mismatch", IntegrityError)
    return bytes(out)


def read(client, prefix, run_id, index=None, *, legacy_v1=False):
    """Read all calls or one zero-based call from a closed trace.

    Direct captures fetch one pool. Ordinary database forks can follow a
    chain of parent objects. Only request legacy_v1 for an older server:
    its response cannot authenticate the logical prefix.
    """
    version = 1 if legacy_v1 else 2
    query = {"prefix": prefix, "run_id": format_run_id(run_id), f"byte_pool_v{version}": "true"}
    _, _, data = client._request_raw("GET", "/v1/s3/record", query=query, accept="application/octet-stream")
    magic = b"MQSP" + version.to_bytes(2, "little") + parse_run_id_u128(run_id).to_bytes(16, "little")
    _chk(len(data) >= 58 and data.startswith(magic), "Wrong span response", IntegrityError)
    frame = memoryview(data)[:-32]
    digest = hashlib.sha256()
    if not legacy_v1:
        digest.update(prefix.strip().strip("/").encode("utf-8") + b"\0")
    digest.update(frame)
    _chk(hmac.compare_digest(digest.digest(), data[-32:]), "Span checksum mismatch", IntegrityError)
    end = 26 + int.from_bytes(data[22:26], "little")
    _chk(end < len(frame), "Truncated span response", IntegrityError)
    try:
        calls = json.loads(data[26:end])
    except (ValueError, RecursionError) as exc:
        raise IntegrityError("Malformed span index") from exc
    return _replay(frame[end:], calls, index)


def replay(record, index=None):
    """Decode the ordinary get_run view, including on servers without the binary read route."""
    _chk(record.tokenizer == _SPEC and len(record.steps) == 1, "Expected a byte capture")
    step = record.steps[0]
    try:
        pool = bytes(step.tokens)
    except (ValueError, TypeError, OverflowError) as exc:
        raise IntegrityError("Invalid byte capture") from exc
    return _replay(pool, step.attributes.get("calls_v1"), index)


def _replay(pool, calls, index):
    try:
        _chk(type(calls) is list and calls, "Invalid span index", IntegrityError)

        total = 0

        def one(call):
            nonlocal total
            endpoint, start, end, status, req, resp = call
            _chk(_valid(endpoint, start, end, status), "Invalid stored span metadata", IntegrityError)
            total += req[0] + resp[0]
            _chk(total <= _MAX_TRACE, "Trace exceeds expansion limit", IntegrityError)
            request = _body(pool, req)
            _chk(request, "Missing request body", IntegrityError)
            return Span(endpoint, start, end, request, _body(pool, resp), status)

        if index is None:
            return [one(c) for c in calls]
        _chk(type(index) is int and 0 <= index < len(calls), "Invalid call index")
        return one(calls[index])
    except (ValueError, KeyError, IndexError, TypeError, OverflowError) as exc:
        raise IntegrityError("Malformed byte capture") from exc
