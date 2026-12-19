"""Zero-dependency HTTP/1.1 and binary client: a lean socket transport with a TTL keep-alive pool, pipelining and
streaming IO."""

from __future__ import annotations
import array
import builtins
import io
import itertools
import json
import math
import mmap
import operator
import os
import queue
import socket
import ssl
import struct
import sys
import re
import logging
import random
import time
import urllib.parse
from contextlib import contextmanager
from contextvars import ContextVar
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Iterator, Mapping, Sequence, TypeVar
from . import _mqin
from ._blake3 import hash_tokens_blake3

from .errors import (
    AuthError,
    BucketError,
    CorruptionError,
    IntegrityError,
    InvalidInputError,
    AlreadyExistsError,
    BranchPinnedError,
    LegalHoldError,
    MaxQError,
    MaxQPermissionError,
    NotFoundError,
    QuotaExceededError,
    IndexBackpressureError,
    RateLimitedError,
    TokenizerMismatchError,
    TransportError,
    _chk,
)
from ._records import RecordClient
from .primitives import PrimitivesClient
from .query import QueryClient
from ._atif_records import AtifRecords
from .mqtr import (
    DEFAULT_GRPO_EPS,
    MQTR_MAGIC,
    MQTR_VERSION_V3,
    MqtrV3Batch,
    TreePackedBatch,
    decode_mqtr_v2,
    decode_mqtr_v3,
)
from .types import (
    DiffResult,
    DiffSegment,
    LcpMatch,
    RunIdLike,
    S3ExportResult,
    S3RebuildResult,
    TokenizerSpec,
    _U32_CODE,
    _u32_array_from_le_bytes,
    _uuid_bytes_to_str,
    format_run_id,
    run_id_to_path as _rp_id,
)

_Map = Mapping[str, Any]
_Seq = Sequence[Any]
_BinIn = Any
_OptMap = Mapping[str, Any] | None
_Hdrs = Mapping[str, str] | None
_OptS = str | None
_OptI = int | None
_T = TypeVar("_T")
_OptF = float | None
_OptB = bool | None
_OptRid = RunIdLike | None
_OptTok = TokenizerSpec | None
_OptSI = Sequence[int] | None
_OptSF = Sequence[float] | None
_Octet = "application/octet-stream"
_MQSL_V2_MIME = "application/vnd.maxq.select+v2"
_USAGE = struct.Struct("<9Q")
_UA = "maxq-python/0.1.0"
_CHUNK_SIZE = 262_144
# Larger MQIN v1 bodies are split at run boundaries.
_MAX_INGEST_BODY = 1 << 30
_BULK_PATH_BYTES = 128 << 20
_POOL_TTL = 40.0
_MAX_WAIT = 60.0
# Default total time one call waits out the server's pacing delays (429 with retry_after_ms) before it raises.
_RATE_LIMIT_WAIT = 120.0
# While waiting out a pacing delay, on_rate_limit hears from the client at least this often.
_PACING_REPORT = 10.0
# A refusal at the tenant's concurrency limit is retried after the server's estimate, doubled per attempt up to
# this many seconds, with jitter so that refused callers do not return together.
_CONCURRENCY_BACKOFF_CAP = 1.0
_log = logging.getLogger("maxq")
_BODY_COMPRESSION = ("auto", "off")
_MAX_PREALLOC = 2 << 30
_IDEM = frozenset({"GET", "HEAD"})
# POST endpoints that only read, so a request lost with a stale pooled connection may be sent again like a GET.
_READ_ONLY_POSTS = frozenset(
    "/v1/s3/" + name
    for name in (
        "rebuild-batch",
        "record/search",
        "query",
        "record/training",
        "select",
        "search",
        "search-approx",
        "export",
        "open",
        "tcg/query",
        "tcg/open",
        "rl/pack-tree",
        "primitives/curriculum-band",
        "primitives/tree-values",
        "primitives/policy-frontier",
        "primitives/lineage-tree",
        "primitives/pack-budget",
    )
)
_MQSQ_MAGIC = b"MQSQ"
_MQSR_MAGIC = b"MQSR"
_MQSQ_HDR = struct.Struct("<4sBBBBIIIII")
_MQSR_HDR = struct.Struct("<4sB3sIQQQQ")
_MQSR_HIT = struct.Struct("<16sfI")
# MQSR v2 carries the true round trips, requests and bytes plus separate LCP and partition fields.
_MQSR2_HDR = struct.Struct("<4sBBHIIQQIIQQQQ")
_MQSR2_HIT = struct.Struct("<16sfII")
_MQSR_MODES = {1: "vector", 2: "keyword", 3: "prefix"}
# Highest MQSR version this client decodes; servers that predate v2 ignore the header and send v1.
_MQSR_ACCEPT = {"x-maxq-mqsr-version": "2"}
_MQSQ_MODES = {mode: code for code, mode in _MQSR_MODES.items()}
S3_PREFIX_SEARCH_MAX_TOKENS = 2_048
_RECV_BUF = 65_536
_MAX_HEAD = 65_536
_COALESCE_BODY = 16_384
_PIPE_DEPTH = 16
# Most targets one rebuild-batch request carries (the server's limit), and the MQRB v1 head and record sizes.
_REBUILD_BATCH_MAX = 4096
# A rebuild batch is split over at most this many concurrent requests, each of at least _REBUILD_LANE_MIN runs.
_REBUILD_LANES = 4
_REBUILD_LANE_MIN = 32
_MQRB_HEAD = 16
_MQRB_REC = 80
_PIPE_WINDOW_BYTES = 65_536
_UNRESERVED = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-~"
_DROP_UNRESERVED = str.maketrans("", "", _UNRESERVED)
# Kernel receive/send timeouts need a `struct timeval`; the layout below is the Linux one.
_KERNEL_TIMEOUTS = sys.platform.startswith("linux") and hasattr(socket, "SO_RCVTIMEO")
_TIMEVAL = struct.Struct("ll")
_FIXED = 0
_CHUNKED = 1
_UNTIL_CLOSE = 2


class _PeerClosedError(ConnectionError):
    """The server closed the connection before a complete response arrived."""


class _StaleConnError(ConnectionError):
    """A pooled connection was already closed locally, so no byte of the request was sent."""


class _BadResponseError(ConnectionError):
    """The bytes received are not a well-formed HTTP/1.x response."""


_RECONN_ERR = (ConnectionError,)
_CODE_ERR: dict[str, type[MaxQError]] = {
    "QUOTA_EXCEEDED": QuotaExceededError,
    "ALREADY_EXISTS": AlreadyExistsError,
    "BRANCH_PINNED": BranchPinnedError,
    "LEGAL_HOLD": LegalHoldError,
    "INTEGRITY_VIOLATION": IntegrityError,
    "CORRUPTION": CorruptionError,
}
_STATUS_ERR = (
    (401, "UNAUTHORIZED", AuthError),
    (403, "FORBIDDEN", MaxQPermissionError),
    (404, "NOT_FOUND", NotFoundError),
)


def _safe_close(c: Any) -> None:
    try:
        c.close()
    except Exception:
        pass


def _timeout_err(exc: OSError) -> OSError:
    # Under SO_RCVTIMEO/SO_SNDTIMEO an expired timeout comes back as EAGAIN (BlockingIOError) on a blocking socket;
    # report it as the socket-level timeout it replaces.
    return TimeoutError("timed out") if isinstance(exc, BlockingIOError) else exc


def _qv(v: str) -> str:
    # Most query values (prefixes, run ids, numbers) are all unreserved characters; skipping quote_plus for them
    # yields the same bytes as urllib.parse.urlencode at a fraction of the cost.
    if not v.translate(_DROP_UNRESERVED):
        return v
    return urllib.parse.quote_plus(v, safe="")


def _no_crlf(s: str, what: str) -> str:
    _chk("\r" not in s and "\n" not in s, f"invalid {what}: CR/LF not allowed", InvalidInputError)
    return s


def _is_ascii_int(s: str) -> bool:
    # str.isdigit also accepts digits such as "\u00b2" that int() rejects; HTTP integers are ASCII decimal only.
    return s.isascii() and s.isdigit()


def _parse_head(raw: str) -> tuple[int, dict[str, str], bool]:
    """Parse a response head (status line plus header lines, no final CRLF) into status, headers and keep-alive.

    Header names are lower-cased and repeated headers are joined with ", ", as RFC 9110 allows for list fields.
    """
    lines = raw.split("\r\n")
    ver, _, rest = lines[0].partition(" ")
    code = rest[:3]
    if not (ver.startswith("HTTP/1.") and len(code) == 3 and _is_ascii_int(code)):
        raise _BadResponseError(f"malformed HTTP status line: {lines[0][:80]!r}")
    headers: dict[str, str] = {}
    for ln in lines[1:]:
        k, sep, v = ln.partition(":")
        if not sep:
            raise _BadResponseError(f"malformed HTTP header line: {ln[:80]!r}")
        k = k.strip().lower()
        # HTTP optional whitespace is SP / HTAB. Other octets belong to the field value.
        v = v.strip(" \t")
        old = headers.get(k)
        headers[k] = v if old is None else f"{old}, {v}"
    tokens = headers.get("connection")
    if tokens is None:
        keep = ver == "HTTP/1.1"
    else:
        ts = {t.strip() for t in tokens.lower().split(",")}
        keep = "close" not in ts and (ver == "HTTP/1.1" or "keep-alive" in ts)
    return int(code), headers, keep


def _framing(method: str, status: int, headers: Mapping[str, str]) -> tuple[int, int]:
    """How the response body is delimited (RFC 9112 section 6.3): a fixed length, chunked, or until close."""
    if method == "HEAD" or status in (204, 304) or 100 <= status < 200:
        return _FIXED, 0
    te = headers.get("transfer-encoding")
    if te is not None and "chunked" in te.lower():
        return _CHUNKED, 0
    cl = headers.get("content-length")
    if cl is None:
        return _UNTIL_CLOSE, 0
    vals = {v.strip() for v in cl.split(",")}
    n = vals.pop() if len(vals) == 1 else ""
    if not _is_ascii_int(n):
        raise _BadResponseError(f"invalid content-length: {cl!r}")
    return _FIXED, int(n)


def _arm_timeouts(sock: socket.socket, timeout: float) -> None:
    # SO_RCVTIMEO/SO_SNDTIMEO keep the socket in blocking mode, so each recv or send is one syscall. A Python-level
    # socket timeout instead adds a poll() before every call.
    if _KERNEL_TIMEOUTS and timeout > 0:
        sec = int(timeout)
        tv = _TIMEVAL.pack(sec, int((timeout - sec) * 1e6))
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVTIMEO, tv)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, tv)
            sock.settimeout(None)
            return
        except OSError:
            pass
    sock.settimeout(timeout)


class _Conn:
    """One persistent HTTP/1.1 connection: the socket plus a receive buffer that outlives each response.

    Bytes read past the end of one response (pipelined responses) stay in the buffer for the next `read_head`.
    Fixed-length bodies are received straight into their destination buffer, so they are copied exactly once.
    """

    __slots__ = ("sock", "buf", "mv", "lo", "hi")

    def __init__(self, sock: Any) -> None:
        self.sock = sock
        self.buf = bytearray(_RECV_BUF)
        self.mv = memoryview(self.buf)
        self.lo = 0
        self.hi = 0

    def close(self) -> None:
        sock = self.sock
        self.sock = None
        if sock is not None:
            _safe_close(sock)

    def send(self, head: bytes, body: Any, chunked: bool = False) -> None:
        sock = self.sock
        if sock is None:
            raise _StaleConnError("pooled connection already closed")
        if body is None:
            sock.sendall(head)
        elif isinstance(body, (bytes, bytearray, memoryview)):
            if memoryview(body).nbytes <= _COALESCE_BODY:
                # One segment for head plus a small body saves a syscall and a TCP push.
                sock.sendall(b"".join((head, body)))
            else:
                sock.sendall(head)
                sock.sendall(body)
        else:
            sock.sendall(head)
            for chunk in body:
                if not chunk:
                    continue
                if chunked:
                    sock.sendall(b"".join((b"%x\r\n" % len(chunk), chunk, b"\r\n")))
                else:
                    sock.sendall(chunk)
            if chunked:
                sock.sendall(b"0\r\n\r\n")

    def _fill(self) -> None:
        lo = self.lo
        hi = self.hi
        if lo == hi:
            lo = 0
            hi = 0
        elif hi == len(self.buf):
            n = hi - lo
            if lo > 0:
                self.mv[:n] = bytes(self.mv[lo:hi])
            else:
                grown = bytearray(2 * len(self.buf))
                grown[:n] = self.mv[lo:hi]
                self.mv.release()
                self.buf = grown
                self.mv = memoryview(grown)
            lo = 0
            hi = n
        k = self.sock.recv_into(self.mv[hi:])
        if not k:
            raise _PeerClosedError("server closed the connection")
        self.lo = lo
        self.hi = hi + k

    def read_head(self) -> tuple[int, dict[str, str], bool]:
        while True:
            start = self.lo
            end = self.buf.find(b"\r\n\r\n", start, self.hi)
            while end < 0:
                if self.hi - self.lo > _MAX_HEAD:
                    raise _BadResponseError("HTTP response head too large")
                self._fill()
                end = self.buf.find(b"\r\n\r\n", self.lo, self.hi)
            raw = str(self.mv[self.lo : end], "latin-1")
            self.lo = end + 4
            status, headers, keep = _parse_head(raw)
            # 1xx responses are interim and carry no body; the final response follows on the same connection.
            if status >= 200:
                return status, headers, keep

    def read_into(self, out: memoryview, sink: Any = None) -> None:
        """Fill `out` exactly, first from buffered bytes, then by receiving straight into it."""
        n = len(out)
        take = min(self.hi - self.lo, n)
        if take:
            out[:take] = self.mv[self.lo : self.lo + take]
            self.lo += take
            if sink is not None:
                sink.update(out[:take])
        off = take
        recv_into = self.sock.recv_into
        while off < n:
            k = recv_into(out[off:])
            if not k:
                raise _PeerClosedError(f"truncated body: {off}/{n}")
            if sink is not None:
                sink.update(out[off : off + k])
            off += k

    def _line(self) -> bytes:
        end = self.buf.find(b"\r\n", self.lo, self.hi)
        while end < 0:
            if self.hi - self.lo > _MAX_HEAD:
                raise _BadResponseError("HTTP chunk header too large")
            self._fill()
            end = self.buf.find(b"\r\n", self.lo, self.hi)
        line = bytes(self.mv[self.lo : end])
        self.lo = end + 2
        return line

    def iter_body(self, kind: int, n: int, chunk_size: int) -> Iterator[bytes]:
        """Yield the body in pieces of at most `chunk_size` bytes (exactly that, except the last of a section)."""
        if kind == _FIXED:
            while n > 0:
                piece = bytearray(min(chunk_size, n))
                self.read_into(memoryview(piece))
                n -= len(piece)
                yield bytes(piece)
        elif kind == _CHUNKED:
            while True:
                size_s = self._line().split(b";", 1)[0].strip()
                try:
                    size = int(size_s, 16)
                except ValueError:
                    raise _BadResponseError(f"invalid chunk size: {size_s[:40]!r}") from None
                if size == 0:
                    # Trailer fields are not used by the server; read them up to the blank line that ends the body.
                    while self._line():
                        pass
                    return
                yield from self.iter_body(_FIXED, size, chunk_size)
                if self._line():
                    raise _BadResponseError("chunk not followed by CRLF")
        else:
            if self.hi > self.lo:
                yield bytes(self.mv[self.lo : self.hi])
                self.lo = self.hi
            data = self.sock.recv(chunk_size)
            while data:
                yield data
                data = self.sock.recv(chunk_size)

    def read_body(self, kind: int, n: int, sink: Any = None) -> bytearray:
        if kind == _FIXED and n <= _MAX_PREALLOC:
            out = bytearray(n)
            if n:
                self.read_into(memoryview(out), sink)
            return out
        out = bytearray()
        for piece in self.iter_body(kind, n, _CHUNK_SIZE):
            out.extend(piece)
            if sink is not None:
                sink.update(memoryview(bytearray(piece)))
        return out


def _bs(v: bool) -> str:
    return "true" if v else "false"


def _opt(v: Any, fn: Callable[[Any], Any]) -> Any:
    return None if v is None else fn(v)


def _omit(d: _Map) -> dict[str, Any]:
    return {k: v for k, v in d.items() if v is not None}


def _hdr_int(h: Mapping[str, str], k: str, *, req: bool = False) -> int:
    raw = h.get(k)
    if raw is None:
        _chk(not req, f"missing header {k!r}", CorruptionError)
        return 0
    s = raw.strip()
    _chk(_is_ascii_int(s), f"invalid int header {k!r}: {raw!r}", CorruptionError)
    return int(s)


def _selection_map(raw: bytearray) -> Iterator[tuple[int, int, bytes]]:
    """MQES v1 maps selected physical ordinals to token counts and UUIDs."""
    from ._blake3 import blake3_256_parts

    _chk(len(raw) >= 44, "truncated MQES map", CorruptionError)
    magic, version, count = struct.unpack_from("<4sII", raw)
    _chk(magic == b"MQES" and version == 1 and len(raw) == 44 + 24 * count, "invalid MQES map", CorruptionError)
    digest = blake3_256_parts((b"maxq:selection:export:v1", memoryview(raw)[:-32]))
    _chk(digest == raw[-32:], "invalid MQES seal", CorruptionError)
    return struct.iter_unpack("<II16s", memoryview(raw)[12:-32])


def _split_selection(chunks: Iterator[bytes], size: int) -> tuple[bytearray, Iterator[bytes]]:
    prefix = bytearray()
    for chunk in chunks:
        take = min(size - len(prefix), len(chunk))
        prefix.extend(memoryview(chunk)[:take])
        if len(prefix) == size:
            return prefix, itertools.chain((chunk[take:],), chunks) if take < len(chunk) else chunks
    raise CorruptionError("truncated MQES map")


def _selected_records(raw: bytearray, runs: Iterator[bytes | memoryview]) -> Iterator[tuple[str, bytes]]:
    rows = _selection_map(raw)
    row = next(rows, None)
    for index, run in enumerate(runs):
        if row is not None and index == row[0]:
            _chk(len(run) == 4 * row[1], "MQES run length mismatch", CorruptionError)
            yield _uuid_bytes_to_str(row[2]), bytes(run)
            row = next(rows, None)
    _chk(row is None, "MQES ordinal outside export or out of order", CorruptionError)


_STATUS = "x-maxq-export-status"


def _export_status(parts: Iterator[bytes]) -> Iterator[bytes]:
    """Keep the last 64 bytes across arbitrary HTTP boundaries. Do not scan payloads for magic."""
    pending = b""
    for piece in parts:
        if len(piece) >= 64:
            if pending:
                yield pending
            pending = piece
        else:
            pending += piece
            if len(pending) > 64:
                yield pending[:-64]
                pending = pending[-64:]
    _chk(len(pending) >= 64 and pending[-64:-58] == b"MQET\x01\0", "invalid export status", CorruptionError)
    code = pending[-58:].rstrip(b"\0")
    if code:
        _chk(
            code.startswith(b"S3_") and all(x in b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_" for x in code),
            "invalid export code",
            CorruptionError,
        )
        raise BucketError(code.decode(), code=code.decode())
    if len(pending) > 64:
        yield pending[:-64]


class _ExportReader:
    """Present the original length-delimited codec to the bounded capsule decoder."""

    def __init__(self, conn: _Conn, parts: Iterator[bytes]):
        self.sock = conn.sock
        self.parts = parts
        self.tail = memoryview(b"")

    def read_into(self, dst: memoryview) -> None:
        while dst:
            if not self.tail:
                piece = next(self.parts, None)
                _chk(piece, "short export body", CorruptionError)
                self.tail = memoryview(piece)
            n = min(len(dst), len(self.tail))
            dst[:n] = self.tail[:n]
            dst = dst[n:]
            self.tail = self.tail[n:]

    def finish(self) -> None:
        _chk(not self.tail and next(self.parts, None) is None, "trailing export data", CorruptionError)


def _export_length(h: Mapping[str, str]) -> int:
    n = _hdr_int(h, "x-maxq-export-length", req=True)
    if h.get("x-maxq-usage") == "suffix-v1":
        n -= _USAGE.size
    _chk(n >= 0, "invalid export length", CorruptionError)
    return n


def _mqex_runs(chunks: Iterator[bytes], runs: int, tokens: int) -> Iterator[bytes]:
    """Decode MQEX frames independently of HTTP chunk boundaries. Never preallocate from wire counts."""
    tail = memoryview(b"")

    def take(size: int) -> bytes:
        nonlocal tail
        parts = []
        while size:
            if not tail:
                part = next(chunks, None)
                _chk(part, "truncated MQEX stream", CorruptionError)
                tail = memoryview(part)
            n = min(size, len(tail))
            parts.append(tail[:n])
            tail = tail[n:]
            size -= n
        return b"".join(parts)

    while True:
        magic, n = struct.unpack("<4sI", take(8))
        _chk(magic == b"MQEX" and n <= runs and (n or not runs), "invalid MQEX header", CorruptionError)
        lengths = take(8 * n)
        for (count,) in struct.iter_unpack("<Q", lengths):
            _chk(count <= tokens, "MQEX token count exceeds plan", CorruptionError)
            tokens -= count
            yield take(count * 4)
        runs -= n
        if not runs:
            _chk(not tokens and not tail and next(chunks, None) is None, "MQEX totals mismatch", CorruptionError)
            return


def _early_answer(conn: _Conn) -> tuple[int, dict[str, str], bool] | None:
    """The response a server sent before it stopped reading the request, if one arrived; the connection is then not
    reusable."""
    try:
        status, rh, _ = conn.read_head()
    except OSError:
        return None
    return status, rh, False


def _merge_ingest_reports(reports: Sequence[_Map]) -> dict[str, Any]:
    """One report for an ingest sent as several bodies: counts add up, the namespace's state (objects, search
    coverage) is the last body's, and `batches` keeps every body's own report."""
    out = dict(reports[-1])
    for k in (
        "bytes_received",
        "total_runs",
        "total_steps",
        "total_tokens",
        "cumulative_input_tokens",
        "s3_total_bytes",
        "search_partitions",
        "search_bytes",
        "ingest_wall_ms",
    ):
        if all(k in r for r in reports):
            out[k] = sum(r[k] for r in reports)
    if all("rss_mb" in r for r in reports):
        out["rss_mb"] = max(r["rss_mb"] for r in reports)
    skipped = [r["search_skipped"] for r in reports if r.get("search_skipped")]
    if skipped:
        out["search_skipped"] = skipped[0]
    tokens = out.get("total_tokens") or 0
    cum = out.get("cumulative_input_tokens") or 0
    stored = out.get("s3_total_bytes") or 0
    out["bytes_per_unique_token"] = stored / tokens if tokens else 0.0
    out["bytes_per_cumulative_token"] = stored / cum if cum else 0.0
    out["append"] = bool(reports[0].get("append"))
    out["batches"] = [dict(r) for r in reports]
    return out


def _iter_chunks(f: io.IOBase, sz: int = _CHUNK_SIZE) -> Iterator[bytes]:
    chunk = f.read(sz)
    while chunk:
        yield chunk
        chunk = f.read(sz)


def _parse_wait(raw: Any, scale: float = 1.0) -> float | None:
    try:
        v = float(raw) * scale
        return min(max(0.0, v), _MAX_WAIT) if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _header_wait(headers: Mapping[str, str]) -> float | None:
    """The Retry-After wait in seconds, capped at _MAX_WAIT; None when absent or invalid."""
    ra = headers.get("retry-after")
    return None if ra is None else _parse_wait(ra)


def _retry_wait_seconds(headers: Mapping[str, str], body: bytes | bytearray, attempt: int) -> float:
    w = _header_wait(headers)
    if w is not None:
        return w
    if body:
        try:
            p = json.loads(body.decode("utf-8"))
            if isinstance(p, Mapping) and p.get("retry_after_ms") is not None:
                w = _parse_wait(p["retry_after_ms"], 1e-3)
                if w is not None:
                    return w
        except Exception:
            pass
    return min(0.05 * (2**attempt), 5.0)


def _advertised_wait(headers: Mapping[str, str], body: bytes | bytearray) -> float | None:
    """The wait a 429 names: the exact retry_after_ms of the JSON body, else Retry-After (capped like any header)."""
    if body:
        try:
            p = json.loads(body.decode("utf-8"))
            if isinstance(p, Mapping) and p.get("retry_after_ms") is not None:
                v = float(p["retry_after_ms"]) / 1000.0
                if math.isfinite(v) and v >= 0.0:
                    return v
        except Exception:
            pass
    return _header_wait(headers)


def _refusal_code(body: bytes | bytearray) -> str | None:
    """The machine-readable code of an error body, if it has one."""
    if body:
        try:
            p = json.loads(body.decode("utf-8"))
        except Exception:
            return None
        if isinstance(p, Mapping) and isinstance(p.get("code"), str):
            return p["code"]
    return None


def _utc(epoch: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(epoch))


def _paced_error(exc: RateLimitedError, why: str, hint: str) -> RateLimitedError:
    """The 429 the client did not wait out, saying exactly when to send the request again and why it did not."""
    kind = "Index backlog" if exc.code == "INDEX_BACKLOG" else "Rate limited"
    if exc.code == "CONCURRENCY_LIMITED":
        kind = "Concurrency limited"
    ms = exc.retry_after_ms
    if ms is None:
        when = "The server named no wait"
        again = "later"
        retry_at = None
    else:
        retry_at = time.time() + ms / 1000.0
        when = f"The server admits this request after {ms / 1000:.1f} s, at {_utc(retry_at)}"
        again = f"after {ms / 1000:.1f} s"
    msg = (
        f"{kind}: this is a pacing delay, not an account limit. {when}; the client did not wait because {why}."
        f" Send the same request again {again}, or {hint}."
    )
    kw = {"code": exc.code, "status_code": exc.status_code, "details": exc.details, "retry_at": retry_at}
    return type(exc)(msg, retry_after_ms=ms, **kw)


def _pack_le_arr(seq: _Seq | None, tc: str, conv: type) -> tuple[bytes, int]:
    if seq is None:
        return b"", 0
    if isinstance(seq, array.array) and seq.typecode == tc and sys.byteorder == "little":
        return seq.tobytes(), len(seq)
    try:
        # array() converts a list of native ints or floats in C; the per-element conv() below is the slow path
        # for anything else (numpy scalars, ints given as floats), with identical results.
        arr: array.array[Any] = array.array(tc, seq)
    except TypeError:
        arr = array.array(tc, (conv(x) for x in seq))
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes(), len(arr)


def _chk_u32(v: Any, name: str) -> int:
    _chk(not isinstance(v, bool) and isinstance(v, int) and 0 <= v <= 0xFFFF_FFFF, f"{name} must be u32, got {v!r}")
    return v


def _encode_mqsq_v1(
    prefix: str, mode_code: int, *, cold: bool, zero_ram: bool, top_k: int, nprobe: int, vector: _OptSF, tokens: _OptSI
) -> bytes:
    tk = _chk_u32(top_k, "top_k")
    np_ = _chk_u32(nprobe, "nprobe")
    pb = prefix.encode("utf-8")
    (vb, vl) = _pack_le_arr(vector, "f", float)
    (tb, tl) = _pack_le_arr(tokens, _U32_CODE, int)
    _chk(len(pb) <= 0xFFFF_FFFF and vl <= 0xFFFF_FFFF and tl <= 0xFFFF_FFFF, "MQSQ field exceeds u32::MAX")
    return (
        _MQSQ_HDR.pack(_MQSQ_MAGIC, 1, mode_code, int(cold) | (2 if zero_ram else 0), 0, tk, np_, len(pb), vl, tl)
        + pb
        + vb
        + tb
    )


def _decode_mqsr(raw: bytes | bytearray | memoryview, *, prefix: str, mode: str, wall_ms: float) -> dict[str, Any]:
    mv = memoryview(raw).cast("B")
    _chk(len(mv) >= 5, "truncated MQSR header", CorruptionError)
    v2 = mv[4] == 2
    header, hit = (_MQSR2_HDR, _MQSR2_HIT) if v2 else (_MQSR_HDR, _MQSR_HIT)
    _chk(len(mv) >= header.size, "truncated MQSR header", CorruptionError)
    if v2:
        magic, ver, mc, rsv, nh, rtts, s3r, bf, pf, pt, rus, fus, sus, us = header.unpack_from(mv)
        valid = ver == 2 and rsv == 0 and _MQSR_MODES.get(mc) == mode
    else:
        magic, ver, _, nh, s3r, bf, pf, us = header.unpack_from(mv)
        valid = ver == 1
        rtts = int(s3r > 0)
        pt = rus = fus = sus = 0
    _chk(
        magic == _MQSR_MAGIC and valid and len(mv) == header.size + nh * hit.size,
        "invalid MQSR header or length",
        CorruptionError,
    )
    # v1 overloaded the last field: prefix length for prefix hits, partition otherwise.
    hits = [
        {
            "run_id": _uuid_bytes_to_str(row[0][::-1]),
            "score": row[1],
            "lcp_len": row[2] if v2 or mode == "prefix" else 0,
            "partition_id": row[3] if v2 else 0 if mode == "prefix" else row[2],
        }
        for row in hit.iter_unpack(mv[header.size :])
    ]
    result = {
        "prefix": prefix,
        "mode": mode,
        "hits": hits,
        "s3_requests": s3r,
        "s3_rtts": rtts,
        "partitions_fetched": pf,
        "partitions_total": pt,
        "bytes_fetched": bf,
        "routing_us": rus,
        "fetch_us": fus,
        "score_us": sus,
        "server_us": us,
        "wall_ms": wall_ms,
    }
    if not v2:
        result["candidates_scored"] = pf
    return result


def _matching_tokens(a: memoryview, b: memoryview, limit: int, *, suffix: bool = False) -> int:
    lo = 0
    while lo < limit:
        mid = (lo + limit + 1) // 2
        span = slice(-mid * 4, None) if suffix else slice(mid * 4)
        if a[span] == b[span]:
            lo = mid
        else:
            limit = mid - 1
    return lo


def diff_rebuilt_runs(left: S3RebuildResult, right: S3RebuildResult, *, include_tokens: bool = False) -> DiffResult:
    """Token-level diff of two rebuilt runs: the first mismatch and the window that contains every difference."""
    a = memoryview(left.tokens_bytes).cast("B")
    b = memoryview(right.tokens_bytes).cast("B")
    la = len(a) // 4
    lb = len(b) // 4
    shared = _matching_tokens(a, b, min(la, lb))
    if shared == la and shared == lb:
        return DiffResult(left.run_id, right.run_id, True, shared, 0, la, lb, [])
    suffix = _matching_tokens(a, b, min(la, lb) - shared, suffix=True)
    left_end = la - suffix
    right_end = lb - suffix
    left_tokens: list[int] = []
    right_tokens: list[int] = []
    if include_tokens:
        left_tokens = list(left.tokens_array[shared:left_end])
        right_tokens = list(right.tokens_array[shared:right_end])
    seg = DiffSegment((shared, left_end), (shared, right_end), left_tokens, right_tokens)
    return DiffResult(left.run_id, right.run_id, False, shared, suffix, la, lb, [seg])


def _parse_json(raw: bytes | bytearray, ctx: str) -> Any:
    if not raw:
        return {}
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise CorruptionError(f"bad JSON from {ctx}: {e}") from e


def _json_dict(raw: bytes | bytearray, ctx: str, wall_ms: _OptF = None) -> dict[str, Any]:
    p = _parse_json(raw, ctx)
    out = dict(p) if isinstance(p, Mapping) else {"result": p}
    if wall_ms is not None:
        out["wall_ms"] = wall_ms
    return out


def _read_uleb128_py(buf: memoryview, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    end = len(buf)
    while True:
        _chk(pos < end, "truncated MQSL v2 ULEB128", CorruptionError)
        b = buf[pos]
        pos += 1
        if shift == 126:
            _chk(0 < b <= 3, "MQSL v2 ULEB128 overflow", CorruptionError)
            return val | (b << 126), pos
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            _chk(shift == 0 or b != 0, "MQSL v2 non-canonical ULEB128", CorruptionError)
            return val, pos
        shift += 7


def _parse_mqsl_v2_pages(
    raw: bytes | bytearray | memoryview, ctx: str
) -> tuple[list[dict[str, Any]], int, dict[str, Any]]:
    mv = memoryview(raw).cast("B")
    _chk(len(mv) >= 13 and mv[:6].tobytes() == b"MQSL\x02\x00", f"bad MQSL v2 header from {ctx}", CorruptionError)
    _chk(struct.unpack_from("<H", mv, 6)[0] == 0, f"unsupported MQSL v2 flags from {ctx}", CorruptionError)
    pos = 8
    total = 0
    pages: list[dict[str, Any]] = []
    n = len(mv)
    while True:
        _chk(pos < n, f"missing MQSL v2 trailer from {ctx}", CorruptionError)
        kind = mv[pos]
        pos += 1
        if kind == 0:
            _chk(pos + 4 <= n, f"truncated MQSL v2 trailer from {ctx}", CorruptionError)
            tlen = struct.unpack_from("<I", mv, pos)[0]
            pos += 4
            _chk(tlen > 0 and pos + tlen == n, f"bad MQSL v2 trailer len from {ctx}", CorruptionError)
            meta = _parse_json(mv[pos : pos + tlen].tobytes(), ctx)
            _chk(isinstance(meta, Mapping), f"bad MQSL v2 trailer from {ctx}", CorruptionError)
            return pages, total, dict(meta)
        if kind == 1:
            _chk(pos + 20 <= n, f"truncated MQSL v2 span from {ctx}", CorruptionError)
            base = int.from_bytes(mv[pos : pos + 16], "little")
            count = struct.unpack_from("<I", mv, pos + 16)[0]
            _chk(count > 0 and base + count - 1 < (1 << 128), f"bad MQSL v2 span from {ctx}", CorruptionError)
            pos += 20
            total += count
            pages.append(
                {"kind": "span", "base_run_id": base, "bit_count": count, "match_count": count, "bitmap": None}
            )
        elif kind in (2, 3):
            _chk(pos + 28 <= n, f"truncated MQSL v2 bitmap from {ctx}", CorruptionError)
            base = int.from_bytes(mv[pos : pos + 16], "little")
            bit_count, match_count, plen = struct.unpack_from("<III", mv, pos + 16)
            pos += 28
            need = (bit_count + 7) // 8
            _chk(
                bit_count > 0
                and match_count <= bit_count
                and pos + plen <= n
                and base + bit_count - 1 < (1 << 128)
                and (kind == 3 or plen == need),
                f"bad MQSL v2 bitmap record from {ctx}",
                CorruptionError,
            )
            payload = mv[pos : pos + plen]
            pos += plen
            if kind == 3:
                raise CorruptionError("unsupported compressed bitmap")
            else:
                bm = payload
            total += match_count
            pages.append(
                {
                    "kind": "bitmap",
                    "base_run_id": base,
                    "bit_count": bit_count,
                    "match_count": match_count,
                    "bitmap": bm,
                }
            )
        elif kind == 4:
            _chk(pos + 8 <= n, f"truncated MQSL v2 delta chunk from {ctx}", CorruptionError)
            count, blen = struct.unpack_from("<II", mv, pos)
            pos += 8
            _chk(
                count > 0 and count <= blen and pos + blen <= n, f"bad MQSL v2 delta chunk from {ctx}", CorruptionError
            )
            pages.append(
                {
                    "kind": "deltas",
                    "count": count,
                    "match_count": count,
                    "payload": mv[pos : pos + blen],
                }
            )
            pos += blen
            total += count
        else:
            raise CorruptionError(f"unknown MQSL v2 record kind {kind} from {ctx}")


def _decode_mqsl_v2_pure(raw: bytes | bytearray, ctx: str) -> dict[str, Any]:
    pages, _, out = _parse_mqsl_v2_pages(raw, ctx)
    ids: list[str] = []
    append = ids.append
    prev = 0
    for pg in pages:
        kind = pg["kind"]
        if kind == "span":
            base = pg["base_run_id"]
            for i in range(pg["bit_count"]):
                append(format_run_id(base + i))
        elif kind == "bitmap":
            base = pg["base_run_id"]
            bit_count = pg["bit_count"]
            bm = bytes(pg["bitmap"])
            emitted = 0
            rem_bits = bit_count & 7
            if rem_bits:
                _chk((bm[-1] >> rem_bits) == 0, f"nonzero trailing MQSL v2 bits from {ctx}", CorruptionError)
            for bi, byte in enumerate(bm):
                if not byte:
                    continue
                bit_off = bi << 3
                while byte:
                    lsb = byte & -byte
                    tz = lsb.bit_length() - 1
                    byte ^= lsb
                    append(format_run_id(base + bit_off + tz))
                    emitted += 1
            _chk(emitted == pg["match_count"], f"MQSL v2 bitmap popcount mismatch from {ctx}", CorruptionError)
        else:
            chunk = pg["payload"]
            cp = 0
            for _ in range(pg["count"]):
                delta, cp = _read_uleb128_py(chunk, cp)
                prev += delta
                _chk(prev < (1 << 128), f"MQSL v2 delta overflow from {ctx}", CorruptionError)
                append(format_run_id(prev))
            _chk(cp == len(chunk), f"MQSL v2 delta len mismatch from {ctx}", CorruptionError)
    out["run_ids"] = ids
    return out


def _decode_mqsl_v2(raw: bytes | bytearray, ctx: str, *, as_bitmap: bool = False) -> dict[str, Any]:
    if as_bitmap:
        pages, total, out = _parse_mqsl_v2_pages(raw, ctx)
        out["pages"] = pages
        out["total_matches"] = total
        return out
    return _decode_mqsl_v2_pure(raw, ctx)


_MQTC_MAGIC = b"MQTC"
_MQTC_HDR = struct.Struct("<4sII")
_MQTC_ITEM = struct.Struct("<IBBQII")


def _decode_mqtc_frame_dict(mv: memoryview, prefix: str, run_id: str, call_idx: int) -> dict[str, Any]:
    _chk(len(mv) >= _MQTC_HDR.size, "truncated MQTC call frame header", CorruptionError)
    magic, in_cnt, out_cnt = _MQTC_HDR.unpack_from(mv, 0)
    _chk(magic == _MQTC_MAGIC, f"invalid MQTC magic: {magic!r}", CorruptionError)
    off = _MQTC_HDR.size
    total = len(mv)

    def rd(count: int) -> list[dict[str, Any]]:
        nonlocal off
        items: list[dict[str, Any]] = []
        for _ in range(count):
            _chk(off + _MQTC_ITEM.size <= total, "truncated MQTC item header", CorruptionError)
            iid, role, is_err, ts_ms, tl, pl = _MQTC_ITEM.unpack_from(mv, off)
            off += _MQTC_ITEM.size
            _chk(is_err <= 1 and off + tl + pl <= total, "corrupt MQTC item payload", CorruptionError)
            items.append(
                {
                    "item_id": iid,
                    "role": role,
                    "tool_name": bytes(mv[off : off + tl]).decode("utf-8", errors="replace"),
                    "is_error": bool(is_err),
                    "ts_ms": ts_ms,
                    "text": bytes(mv[off + tl : off + tl + pl]).decode("utf-8", errors="replace"),
                }
            )
            off += tl + pl
        return items

    in_items = rd(in_cnt)
    out_items = rd(out_cnt)
    _chk(off == total, f"MQTC trailing bytes: {total - off}", CorruptionError)
    return {
        "prefix": prefix,
        "run_id": run_id,
        "call_idx": int(call_idx),
        "input_items": in_items,
        "output_items": out_items,
    }


def _build_tcg_query_body(
    *,
    run_id: RunIdLike | None = None,
    role: _OptI = None,
    tool_name: str | None = None,
    is_error: bool | None = None,
    eval_tag: str | None = None,
    eval_passed: bool | None = None,
    keywords: Sequence[str] | None = None,
    min_ts_ms: _OptI = None,
    max_ts_ms: _OptI = None,
    desc: bool = False,
    limit: int = 10,
    cold: bool = False,
) -> dict[str, Any]:
    body: dict[str, Any] = {"desc": bool(desc), "limit": int(limit), "cold": bool(cold)}
    for k, v, fn in (
        ("run_id", run_id, format_run_id),
        ("role", role, int),
        ("tool_name", tool_name, str),
        ("is_error", is_error, bool),
        ("eval_tag", eval_tag, str),
        ("eval_passed", eval_passed, bool),
        ("min_ts_ms", min_ts_ms, int),
        ("max_ts_ms", max_ts_ms, int),
    ):
        if v is not None:
            body[k] = fn(v)
    if keywords is not None:
        body["keywords"] = [str(w) for w in keywords]
    return body


class MaxQClient(RecordClient, AtifRecords, QueryClient, PrimitivesClient):
    """Thread-safe pure-stdlib HTTP and binary client for MaxQ Server."""

    @classmethod
    def regional(cls, region: str, api_key: str, *, domain: str, **options: Any) -> MaxQClient:
        """Connect to an AWS region on the service domain supplied by your operator."""
        labels = domain.split(".")
        host = f"{region}.aws.{domain}"
        _chk(
            len(host) <= 253
            and len(labels) >= 2
            and all(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", part) for part in [region, *labels]),
            "Use a region name and the service DNS domain, not a URL.",
        )
        return cls(f"https://{host}", api_key, **options)

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        api_key: _OptS = None,
        tenant_id: _OptS = None,
        timeout: float = 30.0,
        *,
        ssl_context: ssl.SSLContext | None = None,
        pool_size: int = 16,
        max_retries: int | None = None,
        pool_idle_ttl: float = _POOL_TTL,
        rate_limit_wait: float | None = _RATE_LIMIT_WAIT,
        on_rate_limit: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """`base_url` is `http://host[:port]`, `https://host[:port]`, or `http+unix://<url-encoded socket path>` for a
        server bound to a Unix domain socket, each with an optional base path.

        A rate-limited (429) call waits exactly the time the server names, then sends the request again, while that
        wait fits in what is left of `rate_limit_wait` seconds (in total per call; None or math.inf for no limit) and,
        when `max_retries` is given, at most that many times. A refusal at the tenant's concurrency limit
        (`CONCURRENCY_LIMITED`: the tenant's other requests hold every slot) waits the server's estimate, doubled on
        each further refusal up to one second, with jitter. Otherwise it raises `RateLimitedError` at once, with
        `retry_after_ms` and `retry_at` saying when to send the request again. A refused request was not applied.
        `max_retries` (default 2) also bounds retries of interrupted transfers and of cluster 503 replies.
        `on_rate_limit(event)` hears when each wait starts and every 10 s of it; it may raise to stop waiting.
        Without it, waits of a second or more are logged on the "maxq" logger.
        """
        hint = "Invalid server URL. Use the supplied base URL, including https://, without credentials or query."
        try:
            parsed = urllib.parse.urlsplit(base_url.rstrip("/"))
            port = parsed.port
        except (ValueError, AttributeError):
            raise InvalidInputError(hint) from None
        _chk(
            parsed.scheme in ("http", "https", "http+unix")
            and bool(parsed.hostname)
            and parsed.username is None
            and not parsed.query
            and not parsed.fragment,
            hint,
        )
        assert parsed.hostname is not None
        self.base_url = base_url.rstrip("/")
        self._scheme = parsed.scheme
        self._unix_path = urllib.parse.unquote(parsed.netloc) if parsed.scheme == "http+unix" else None
        self._host = parsed.hostname
        self._port = 0 if self._unix_path is not None else port or (443 if parsed.scheme == "https" else 80)
        self._host_hdr = "localhost" if self._unix_path is not None else parsed.netloc.rpartition("@")[2]
        self._base_path = parsed.path.rstrip("/")
        self._selection_routes: dict[tuple[str, int, str, str], dict[str, Any]] = {}
        self.api_key = api_key
        self.tenant_id = tenant_id
        self.timeout = float(timeout)
        self.max_retries = 2 if max_retries is None else max(0, int(max_retries))
        # Server-paced 429 replies are bounded by rate_limit_wait alone unless max_retries is given explicitly.
        self._paced_retries = None if max_retries is None else self.max_retries
        _chk(
            rate_limit_wait is None or float(rate_limit_wait) >= 0.0,
            "rate_limit_wait must be a number of seconds >= 0, or None for no limit",
        )
        self.rate_limit_wait = None if rate_limit_wait is None else float(rate_limit_wait)
        self.on_rate_limit = on_rate_limit
        self._pool_idle_ttl = max(0.0, float(pool_idle_ttl))
        self._ssl = ssl_context or (ssl.create_default_context() if parsed.scheme == "https" else None)
        self._pool: queue.LifoQueue[tuple[_Conn, float]] = queue.LifoQueue(max(1, int(pool_size)))
        self._closed = False
        self._cluster = False
        self._consistency = ContextVar("maxq_consistency", default="strong")
        self._s3_search_binary = None
        self._head_key: tuple[Any, ...] | None = None
        self._head_static = ""

    @contextmanager
    def consistency(self, mode: str) -> Iterator[MaxQClient]:
        """Choose strong or eventual data reads in this context. Mutations always use strong consistency."""
        _chk(mode in ("strong", "eventual"), "consistency must be strong or eventual")
        token = self._consistency.set(mode)
        try:
            yield self
        finally:
            self._consistency.reset(token)

    def _stream_parts(self, conn: _Conn, framing: tuple[int, int], size: int, h: Mapping[str, str]) -> Iterator[bytes]:
        kind, n = framing
        pieces = conn.iter_body(kind, n, size)
        if _STATUS in h:
            _chk(h[_STATUS] == "v1", "unsupported export status", CorruptionError)
            pieces = _export_status(pieces)
        if h.get("x-maxq-usage") != "suffix-v1":
            yield from pieces
            return
        if kind == _FIXED and _STATUS not in h:
            yield from pieces
            tail = bytearray(_USAGE.size)
            conn.read_into(memoryview(tail))
        else:
            # Delay one piece, normally the next piece proves we can yield it without a copy.
            pending = b""
            for piece in pieces:
                if len(piece) >= _USAGE.size:
                    if pending:
                        yield pending
                    pending = piece
                else:
                    pending += piece
                    if len(pending) > _USAGE.size:
                        yield pending[: -_USAGE.size]
                        pending = pending[-_USAGE.size :]
            _chk(len(pending) >= _USAGE.size, "short usage suffix", CorruptionError)
            if len(pending) > _USAGE.size:
                yield pending[: -_USAGE.size]

    def __enter__(self) -> MaxQClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        self._closed = True
        while True:
            try:
                self._pool.get_nowait()[0].close()
            except queue.Empty:
                break

    def _connect(self) -> _Conn:
        if self._unix_path is not None:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                sock.settimeout(self.timeout)
                sock.connect(self._unix_path)
            except BaseException:
                sock.close()
                raise
        else:
            sock = socket.create_connection((self._host, self._port), timeout=self.timeout)
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        if self._ssl is not None:
            # TLS records need the Python-level timeout: a kernel timeout surfaces mid-record as an SSL error.
            sock = self._ssl.wrap_socket(sock, server_hostname=self._host)
            sock.settimeout(self.timeout)
        else:
            _arm_timeouts(sock, self.timeout)
        return _Conn(sock)

    def _acq(self) -> tuple[_Conn | None, bool]:
        """A pooled connection that has not idled past the TTL, or (None, False) when a new one is needed."""
        now = time.monotonic()
        while True:
            try:
                conn, last_used = self._pool.get_nowait()
            except queue.Empty:
                return None, False
            if (now - last_used) <= self._pool_idle_ttl:
                return conn, True
            conn.close()

    def _rel(self, conn: _Conn | None, keep: bool) -> None:
        if conn is None:
            return
        if keep and not self._closed:
            try:
                return self._pool.put_nowait((conn, time.monotonic()))
            except queue.Full:
                pass
        conn.close()

    def _static_head(self) -> str:
        """Host, User-Agent and credential header lines, rebuilt only when `api_key` or `tenant_id` change."""
        key = (self.api_key, self.tenant_id)
        if key != self._head_key:
            lines = [f"Host: {self._host_hdr}\r\n", f"User-Agent: {_UA}\r\n"]
            if self.api_key:
                k = _no_crlf(self.api_key.strip(), "api_key")
                lines.append(f"Authorization: {k if k.lower().startswith('bearer ') else f'Bearer {k}'}\r\n")
            if self.tenant_id:
                lines.append(f"X-MaxQ-Tenant-Id: {_no_crlf(self.tenant_id, 'tenant_id')}\r\n")
            self._head_static = "".join(lines)
            self._head_key = key
        return self._head_static

    def _target(self, path: str, query: _OptMap) -> str:
        fp = f"{self._base_path}{path}"
        if query:
            pairs = [f"{_qv(k)}={_qv(str(v))}" for k, v in query.items() if v is not None]
            if pairs:
                fp = f"{fp}?{'&'.join(pairs)}"
        return fp

    def _build_req(
        self,
        method: str,
        path: str,
        *,
        json_body: _OptMap = None,
        raw_body: Any = None,
        content_type: _OptS = None,
        query: _OptMap = None,
        accept: str = "application/json",
        extra_headers: _Hdrs = None,
    ) -> tuple[bytes, Any, bool]:
        """The request head as bytes, the body, and whether the body must be sent with chunked framing."""
        _chk(not (json_body is not None and raw_body is not None), "cannot specify both json_body and raw_body")
        if raw_body is not None:
            payload = raw_body
            ct = content_type or _Octet
        elif json_body is not None:
            payload = json.dumps(json_body, separators=(",", ":"), ensure_ascii=False).encode()
            ct = content_type or "application/json"
        else:
            payload = None
            ct = content_type
        hdrs: dict[str, str] = {"Accept": accept, "X-MaxQ-Usage": "1"}
        if self._cluster and method not in _IDEM and path not in _READ_ONLY_POSTS:
            hdrs["X-MaxQ-Attempt"] = os.urandom(32).hex()
        if self._consistency.get() == "eventual":
            hdrs["X-MaxQ-Consistency"] = "eventual"
        if ct:
            hdrs["Content-Type"] = ct
        if extra_headers:
            for k, v in extra_headers.items():
                hdrs[_no_crlf(str(k), "header name")] = _no_crlf(str(v), "header value")
        chunked = False
        if payload is None:
            if method not in _IDEM:
                hdrs["Content-Length"] = "0"
        elif isinstance(payload, (bytes, bytearray, memoryview)):
            hdrs["Content-Length"] = str(memoryview(payload).nbytes)
        elif "Content-Length" not in hdrs:
            hdrs["Transfer-Encoding"] = "chunked"
            chunked = True
        dyn = "".join(f"{k}: {v}\r\n" for k, v in hdrs.items())
        target = self._target(path, query)
        head = f"{method} {target} HTTP/1.1\r\n{self._static_head()}{dyn}\r\n".encode("latin-1")
        return head, payload, chunked

    def _send(
        self,
        method: str,
        path: str,
        head: bytes,
        payload: Any,
        *,
        stream: bool,
        chunked: bool = False,
        sink_for: Callable[[Mapping[str, str]], Any] | None = None,
    ) -> tuple[_Conn, int, dict[str, str], bool, Any, Any]:
        """Send one request with 429 back-off and one transparent reconnect of a stale pooled connection.

        Returns (conn, status, headers, keep_alive, body, sink). For `stream=True` and a success status the body is
        not read: `body` is the (framing kind, length) pair and the caller owns `conn` until it calls `_rel`.
        `sink_for(headers)` may return an object whose `update(memoryview)` sees each received piece of a success
        body (used to hash while receiving).
        """
        # A new caller attempt cannot reuse the original write's deduplication header.
        read_only = method in _IDEM or (method == "POST" and path in _READ_ONLY_POSTS)
        is_idem = read_only or self._cluster and b"X-MaxQ-Attempt:" in head
        is_io = isinstance(payload, io.IOBase)
        fstart = payload.tell() if is_io and payload.seekable() else None
        r429 = 0
        paced = 0.0
        rconn = False
        while True:
            (conn, reused) = self._acq()
            sent = False
            # The connection this attempt still owns; whatever escapes while it is set must close it.
            owned = conn
            try:
                if conn is None:
                    conn = self._connect()
                    owned = conn
                if is_io and fstart is not None:
                    payload.seek(fstart)
                sent = True
                try:
                    conn.send(head, _iter_chunks(payload, _CHUNK_SIZE) if is_io else payload, chunked)
                except (BrokenPipeError, ConnectionResetError) as exc:
                    # A server may answer from the head alone (413 for a body over its limit) and close before the
                    # body is read; that answer is already in the receive buffer, and it is the error to report.
                    early = _early_answer(conn)
                    if early is None:
                        raise exc
                    status, rh, keep = early
                else:
                    status, rh, keep = conn.read_head()
                if rh.get("x-maxq-cluster") == "v1":
                    self._cluster = True
                kind, n = _framing(method, status, rh)
                keep = keep and kind != _UNTIL_CLOSE
                if not stream or status >= 400:
                    sink = sink_for(rh) if sink_for is not None and status < 300 else None
                    body = conn.read_body(kind, n, sink)
                    if rh.get("x-maxq-usage") == "suffix-v1":
                        _chk(len(body) >= _USAGE.size, "short usage suffix", CorruptionError)
                        del body[-_USAGE.size :]
                    owned = None
                    self._rel(conn, keep)
                    resend = status in (429, 503)
                    once = resend and (is_io and fstart is None or chunked and not is_io and iter(payload) is payload)
                    if status == 429:
                        paced += self._wait_out_pacing(method, path, rh, body, r429, paced, once)
                        r429 += 1
                        continue
                    if status == 503 and self._cluster and is_idem and r429 < self.max_retries:
                        if once:
                            self._raise_for_status(status, rh, body)
                        time.sleep(_retry_wait_seconds(rh, body, r429))
                        r429 += 1
                        continue
                    if status >= 400:
                        self._raise_for_status(status, rh, body)
                    return conn, status, rh, keep, body, sink
                if kind == _FIXED and _STATUS not in rh and rh.get("x-maxq-usage") == "suffix-v1":
                    _chk(n >= _USAGE.size, "short usage suffix", CorruptionError)
                    n -= _USAGE.size
                # Streaming: the caller now owns the connection.
                owned = None
                return conn, status, rh, keep, (kind, n), None
            except MaxQError as exc:
                exc._read_only = read_only
                self._rel(owned, False)
                raise
            except _RECONN_ERR as exc:
                self._rel(owned, False)
                before = (not sent) or isinstance(exc, _StaleConnError)
                if reused and not rconn and (not is_io or fstart is not None) and (is_idem or before):
                    rconn = True
                    continue
                what = "request" if sent else "connect"
                error = TransportError(f"HTTP {what} failed ({method} {path}). Check the server URL and network: {exc}")
                error._read_only = read_only
                raise error from exc
            except OSError as exc:
                self._rel(owned, False)
                err = _timeout_err(exc)
                error = TransportError(
                    f"HTTP error ({method} {path}). Check the server URL, network and TLS settings: {err}"
                )
                error._read_only = read_only
                raise error from err
            except BaseException:
                self._rel(owned, False)
                raise

    def _wait_out_pacing(
        self,
        method: str,
        path: str,
        headers: Mapping[str, str],
        body: bytes | bytearray,
        attempt: int,
        waited: float,
        once: bool,
    ) -> float:
        """Wait out one 429 and return the seconds waited, or raise its RateLimitedError at once if it may not wait."""
        advertised = _advertised_wait(headers, body)
        wait = min(0.05 * (2**attempt), 5.0) if advertised is None else advertised
        if _refusal_code(body) == "CONCURRENCY_LIMITED":
            base = max(wait, 0.005) * (2 ** min(attempt, 10))
            wait = min(base, _CONCURRENCY_BACKOFF_CAP) * random.uniform(0.5, 1.5)
        limit = math.inf if self.rate_limit_wait is None else self.rate_limit_wait
        cap = self.max_retries if advertised is None or self._paced_retries is not None else None
        if once:
            why = "the request body is a stream that cannot be sent twice"
            hint = "pass the body as bytes or a seekable file to let the client retry"
        elif cap is not None and attempt >= cap:
            why = f"it already retried {attempt} times (max_retries={self.max_retries}) and waited {waited:.1f} s"
            hint = "allow more max_retries to keep waiting"
        elif wait > limit - waited:
            why = f"that is longer than the {max(0.0, limit - waited):.1f} s left of rate_limit_wait={limit:g}"
            hint = "allow a longer rate_limit_wait to wait it out"
        else:
            why = ""
            hint = ""
        if why:
            try:
                self._raise_for_status(429, headers, body)
            except RateLimitedError as exc:
                raise _paced_error(exc, why, hint) from None
        start = time.monotonic()
        retry_at = time.time() + wait
        event = {"event": "rate_limited", "method": method, "path": path, "wait_seconds": wait, "attempt": attempt + 1}
        code = _refusal_code(body)
        if code is not None:
            event["code"] = code
        event["retry_at"] = _utc(retry_at)
        if self.on_rate_limit is None and wait >= 1.0:
            _log.warning(
                "maxq: rate limited (a pacing delay); waiting %.1f s, until %s, before sending %s %s again"
                " (rate_limit_wait=%g, on_rate_limit reports progress)",
                wait,
                event["retry_at"],
                method,
                path,
                limit,
            )
        while True:
            left = wait - (time.monotonic() - start)
            if left <= 0.0:
                return wait
            if self.on_rate_limit is not None:
                self.on_rate_limit({**event, "remaining_seconds": left, "waited_seconds": waited + wait - left})
            time.sleep(min(left, _PACING_REPORT))

    def _request_raw(self, method: str, path: str, **kw: Any) -> tuple[int, dict[str, str], bytearray]:
        head, payload, chunked = self._build_req(method, path, **kw)
        _, status, rh, _, body, _ = self._send(method, path, head, payload, stream=False, chunked=chunked)
        return status, rh, body

    def _request_stream(
        self,
        method: str,
        path: str,
        *,
        query: _OptMap = None,
        accept: str = _Octet,
        extra_headers: _Hdrs = None,
        chunk_size: int = _CHUNK_SIZE,
    ) -> Iterator[bytes]:
        head, _, _ = self._build_req(method, path, query=query, accept=accept, extra_headers=extra_headers)
        conn, _, h, ka, framing, _ = self._send(method, path, head, None, stream=True)
        sz = max(1, int(chunk_size))
        done = False
        try:
            yield from self._stream_parts(conn, framing, sz, h)
            done = True
        except OSError as exc:
            err = _timeout_err(exc)
            raise TransportError(f"HTTP stream read error ({method} {path}): {err}") from err
        finally:
            self._rel(conn, done and ka)

    def _pipelined(
        self, heads: Sequence[bytes], sink_for: Callable[[Mapping[str, str]], Any] | None = None
    ) -> list[tuple[dict[str, str], bytearray, Any] | None]:
        """Send read-only requests back to back on one connection (HTTP/1.1 pipelining) and read the responses in
        order. Slot i holds (headers, body, sink) of a 2xx response, or None for a request that still needs the
        sequential path: every response from the first non-2xx one on, and every request after an I/O error. Only
        pass requests that are safe to send twice.
        """
        out: list[tuple[dict[str, str], bytearray, Any] | None] = [None] * len(heads)
        i = 0
        fresh_retry = False
        force_new = False
        while i < len(heads):
            # A window fits in the socket buffers, so writing it can never block on a server waiting to write.
            j = i
            size = 0
            while j < len(heads) and j - i < _PIPE_DEPTH and (j == i or size + len(heads[j]) <= _PIPE_WINDOW_BYTES):
                size += len(heads[j])
                j += 1
            conn, reused = (None, False) if force_new else self._acq()
            force_new = False
            read = i
            try:
                if conn is None:
                    conn = self._connect()
                conn.send(b"".join(heads[i:j]), None)
                keep = True
                for k in range(i, j):
                    status, rh, keep = conn.read_head()
                    kind, n = _framing("GET", status, rh)
                    if status >= 300:
                        conn.read_body(kind, n)
                        self._rel(conn, False)
                        return out
                    sink = sink_for(rh) if sink_for is not None else None
                    out[k] = (rh, conn.read_body(kind, n, sink), sink)
                    read = k + 1
                    keep = keep and kind != _UNTIL_CLOSE
                    if not keep and k + 1 < j:
                        self._rel(conn, False)
                        return out
            except OSError:
                self._rel(conn, False)
                # A pooled connection the server idle-closed fails before any response: resend the window once on
                # a new connection (the requests are read-only) instead of dropping the batch to sequential.
                if reused and read == i and not fresh_retry:
                    fresh_retry = True
                    force_new = True
                    continue
                return out
            except BaseException:
                self._rel(conn, False)
                raise
            self._rel(conn, keep)
            i = j
        return out

    def _request_json(self, method: str, path: str, **kw: Any) -> Any:
        return _parse_json(self._request_raw(method, path, **kw)[2], f"{method} {path}")

    @staticmethod
    def _raise_for_status(status: int, headers: Mapping[str, str], body: bytes | bytearray) -> None:
        code = None
        msg = ""
        ra_ms = None
        det = {}
        if body:
            try:
                p = json.loads(body.decode("utf-8"))
                if isinstance(p, Mapping):
                    code = str(p["code"]) if p.get("code") is not None else None
                    msg = str(p.get("message") or p.get("error") or "")
                    if p.get("retry_after_ms") is not None:
                        ra_ms = int(p["retry_after_ms"])
                    det = dict(p)
                else:
                    msg = str(p)
            except Exception:
                msg = body.decode("utf-8", errors="replace").strip()
        msg = msg or f"MaxQ API error (HTTP {status})"
        if status == 404 and not code:
            msg += " Check the server URL. Use the base URL without an API route."
        if status == 413 and not code:
            msg += " Split the upload into smaller batches or check the service body limit."
        nc = (code or "").upper()
        if ra_ms is None and "retry-after" in headers:
            w = _parse_wait(headers["retry-after"])
            if w is not None:
                ra_ms = int(w * 1000.0)
        kw: dict[str, Any] = {"status_code": status, "details": det}
        for ms, mc, cls in _STATUS_ERR:
            if status == ms or nc == mc:
                raise cls(msg, code=code or mc, **kw)
        if nc == "TOKENIZER_MISMATCH" or (status in (409, 422) and "tokenizer" in f"{nc} {msg}".lower()):
            raise TokenizerMismatchError(msg, code=code or "TOKENIZER_MISMATCH", **kw)
        if status == 429 and nc == "INDEX_BACKLOG":
            raise IndexBackpressureError(msg, retry_after_ms=ra_ms, code=code, **kw)
        if status == 429 or nc == "RATE_LIMITED":
            if "pacing" not in msg:
                wait = "after the server's wait" if ra_ms is None else f"after {ra_ms / 1000:.1f} s"
                msg += f" This is a pacing delay, not an account limit: send the same request again {wait}."
            raise RateLimitedError(msg, retry_after_ms=ra_ms, code=code or "RATE_LIMITED", **kw)
        if nc.startswith("S3_"):
            raise BucketError(msg, code=code, **kw)
        if nc in _CODE_ERR:
            raise _CODE_ERR[nc](msg, code=code, **kw)
        if status in (400, 422) or nc == "INVALID_INPUT":
            raise InvalidInputError(msg, code=code or "INVALID_INPUT", **kw)
        raise MaxQError(msg, code=code, **kw)

    def _call(self, method: str, path: str, *, timed: bool = False, **kw: Any) -> dict[str, Any]:
        t0 = time.perf_counter()
        _, rh, raw = self._request_raw(method, path, **kw)
        ct = rh.get("content-type", "").split(";", 1)[0].strip().lower()
        if ct == _MQSL_V2_MIME:
            out = _decode_mqsl_v2(raw, f"{method} {path}")
        else:
            d = _parse_json(raw, f"{method} {path}")
            out = dict(d) if isinstance(d, Mapping) else {"result": d}
        if timed:
            out["wall_ms"] = (time.perf_counter() - t0) * 1e3
        return out

    def _get(self, path: str, query: _OptMap = None, *, timed: bool = False) -> dict[str, Any]:
        return self._call("GET", path, query=query, timed=timed)

    def _post(
        self,
        path: str,
        body: _OptMap = None,
        *,
        query: _OptMap = None,
        extra_headers: _Hdrs = None,
        timed: bool = False,
    ) -> dict[str, Any]:
        return self._call("POST", path, json_body=body, query=query, extra_headers=extra_headers, timed=timed)

    def _post_bin(self, path: str, data: _BinIn, *, query: _Map, arg: str, extra: _Hdrs = None) -> dict[str, Any]:
        if isinstance(data, (str, os.PathLike)):
            with builtins.open(data, "rb") as fh:
                return self._post_bin(path, fh, query=query, arg=arg, extra=extra)
        eh: dict[str, str] | None = dict(extra) if extra else None
        if isinstance(data, io.IOBase):
            if data.seekable():
                pos = data.tell()
                end = data.seek(0, os.SEEK_END)
                data.seek(pos)
                eh = {**(eh or {}), "Content-Length": str(max(0, end - pos))}
        else:
            _chk(isinstance(data, (bytes, bytearray, memoryview)), f"{arg} must be bytes/stream/path")
        return self._call("POST", path, raw_body=data, content_type=_Octet, query=query, extra_headers=eh)

    def limits(self) -> dict[str, Any]:
        """This key's tenant: its plan, the limits in force and how many requests, writes and exports it has in
        flight. Any key of the tenant may read it."""
        return self._get("/v1/limits")

    def step_pool(self, prefix: str, *, dataset: str = "agent", service_batch: bool = False, wide: bool = False):
        """Group concurrent immutable step events on one asyncio loop into durable catalog appends.

        With wide=True one upgraded single server can store up to 1024 plain
        events (no masks, logprobs or rewards) in one 4 MiB group.
        With service_batch=True a cluster publishes up to 16,384 events in one
        service transaction, using multiple deltas. Upgrade all nodes first.
        """
        from ._step_pool import StepPool

        return StepPool(self, prefix, dataset, service_batch=service_batch, wide=wide)

    def run_pool(self, prefix: str, *, dataset: str = "agent"):
        """Group concurrent whole-run commits on one asyncio loop. Use stable, independent run IDs."""
        from ._step_pool import RunPool

        return RunPool(self, prefix, dataset)

    def s3_commit_group(self, prefix: str, mqin_data: _BinIn) -> dict[str, Any]:
        """Publish one unsplit catalog group of 1 to 128 self-contained MQIN runs (up to 32 MiB).

        Use distinct, stable IDs. Retry identical runs only. This is not create-only keyed storage.
        """
        query = dict(prefix=prefix, atomic_group="true", whole_runs="true", append="true", compact="false")
        query["build_search"] = "false"
        reply = self._ingest_mqin_body(mqin_data, query)
        _chk(reply.get("codec") == "mqdg-v1", "expected atomic group publication")
        return reply

    def s3_ingest_mqin(
        self,
        prefix: str,
        mqin_data: _BinIn,
        *,
        compression_level: int = 3,
        seekable_v2: bool = True,
        mcap_v3: bool = False,
        append: bool = False,
        compact: bool = True,
        journal: bool | None = None,
        cluster_by_metadata: bool = False,
        index_breakdown: bool = False,
        build_search: bool = True,
        dim: int = 128,
        body_compression: str = "auto",
        max_body_bytes: int = _MAX_INGEST_BODY,
    ) -> dict[str, Any]:
        """Ingests an MQIN body into the namespace at `prefix`.

        HTTP request bodies are sent uncompressed.

        An MQIN v1 body larger than `max_body_bytes` (the server's default limit) is sent as a sequence of bodies cut
        at run boundaries, each at most that size: the first with `append`, every later one appended. Server memory
        then stays bounded by one batch whatever the corpus size. This applies to bytes, paths, seekable files and
        buffered streams (which are read one batch at a time); other bodies are sent whole. Batches commit one by
        one, so if one fails the earlier ones stay ingested, and the error's `details["batches_committed"]` says how
        many did. The reply adds up the batches' counts and lists each batch's own reply under `batches`.

        """
        _chk(body_compression in _BODY_COMPRESSION, f"body_compression must be one of {_BODY_COMPRESSION}")
        limit = int(max_body_bytes)
        _chk(limit > len(_mqin.MQIN_V1_HEADER), "max_body_bytes must exceed the 8-byte MQIN header")
        query = {
            "prefix": prefix,
            "compression_level": int(compression_level),
            "seekable_v2": _bs(seekable_v2),
            "mcap_v3": _bs(mcap_v3),
            "append": _bs(append),
            "compact": _bs(compact),
            **({"cluster_by_metadata": "true"} if cluster_by_metadata else {}),
            **({"index_breakdown": "true"} if index_breakdown else {}),
            **({"journal": _bs(journal)} if journal is not None else {"combined": "true"}),
            "build_search": _bs(build_search),
            "dim": int(dim),
        }
        if isinstance(mqin_data, (str, os.PathLike)):
            with builtins.open(mqin_data, "rb") as fh:
                result = self._ingest_mqin_stream(fh, query, limit)
                # A bulk import can exceed the host page cache many times over.
                # Release completed files, not the next prefetched input. Never
                # change caller-owned streams or fail a committed write on advice.
                if hasattr(os, "POSIX_FADV_DONTNEED"):
                    try:
                        size = os.fstat(fh.fileno()).st_size
                        if size >= _BULK_PATH_BYTES:
                            os.posix_fadvise(fh.fileno(), 0, size, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass
                return result
        if isinstance(mqin_data, io.IOBase):
            return self._ingest_mqin_stream(mqin_data, query, limit)
        _chk(isinstance(mqin_data, (bytes, bytearray, memoryview)), "mqin_data must be bytes/stream/path")
        mv = memoryview(mqin_data).cast("B")
        if len(mv) <= limit or not _mqin.is_v1(mv):
            return self._ingest_mqin_body(mqin_data, query)
        spans = _mqin.split_v1(mv, limit)
        return self._ingest_mqin_batches(((_mqin.MQIN_V1_HEADER, mv[a:b]) for a, b in spans), query)

    def _ingest_mqin_body(self, body: _BinIn, query: _Map) -> dict[str, Any]:
        """Send one body with an optional separate batch header."""
        path = "/v1/s3/ingest"
        head, part = body if isinstance(body, tuple) else (None, body)
        headers = {}
        if head is None:
            return self._post_bin(path, part, query=query, arg="mqin_data", extra=headers or None)
        headers["Content-Length"] = str(len(head) + memoryview(part).nbytes)
        return self._call("POST", path, raw_body=(head, part), content_type=_Octet, query=query, extra_headers=headers)

    def _ingest_mqin_stream(self, f: io.IOBase, query: _Map, limit: int) -> dict[str, Any]:
        """Ingests an MQIN body read from `f`: whole when it fits `limit` or is not MQIN v1, else in batches, mapped
        from a file or read one batch at a time."""
        if f.seekable():
            pos = f.tell()
            size = f.seek(0, os.SEEK_END) - pos
            f.seek(pos)
            if size <= limit:
                return self._ingest_mqin_body(f, query)
            head = f.read(len(_mqin.MQIN_V1_HEADER))
            f.seek(pos)
            if not _mqin.is_v1(head):
                return self._ingest_mqin_body(f, query)
            try:
                mapped = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            except (OSError, ValueError, io.UnsupportedOperation):
                mapped = None
            if mapped is not None:
                mv = memoryview(mapped)[pos:]
                spans = _mqin.split_v1(mv, limit)
                bodies = ((_mqin.MQIN_V1_HEADER, mv[a:b]) for a, b in spans)
                return self._ingest_mqin_batches(bodies, query)
        else:
            peek = getattr(f, "peek", None)
            if peek is None or not _mqin.is_v1(peek(len(_mqin.MQIN_V1_HEADER))):
                return self._ingest_mqin_body(f, query)
        f.read(len(_mqin.MQIN_V1_HEADER))
        return self._ingest_mqin_batches(_mqin.read_v1_batches(f, limit), query)

    def _ingest_mqin_batches(self, bodies: Iterator[Any], query: _Map) -> dict[str, Any]:
        """Ingests each body (bytes, or a header and a slice sent back to back), every one after the first appended,
        and merges the replies."""
        reports: list[dict[str, Any]] = []
        for body in bodies:
            q = dict(query) if not reports else {**query, "append": "true"}
            try:
                reports.append(self._ingest_mqin_body(body, q))
            except MaxQError as exc:
                exc.details["batches_committed"] = len(reports)
                raise
        return reports[0] if len(reports) == 1 else _merge_ingest_reports(reports)

    def s3_commit_v4(
        self,
        prefix: str,
        mqin_data: _BinIn | _Map,
        *,
        compression_level: int = 3,
        seekable_v2: bool = True,
        mcap_v3: bool = True,
        writer_id: int = 1,
        _session: bool = False,
    ) -> dict[str, Any]:
        if isinstance(mqin_data, Mapping):
            return self._post("/v1/s3/commit-v4", {"prefix": prefix, "writer_id": int(writer_id), **mqin_data})
        return self._post_bin(
            "/v1/s3/commit-v4",
            mqin_data,
            arg="mqin_data",
            query={
                "prefix": prefix,
                **({"session": "true"} if _session else {}),
                "compression_level": int(compression_level),
                "seekable_v2": _bs(seekable_v2),
                "mcap_v3": _bs(mcap_v3),
                "writer_id": int(writer_id),
            },
        )

    def _rebuild_head(
        self,
        prefix: str,
        run_id: RunIdLike,
        step_idx: _OptI,
        cold: bool,
        zero_ram: bool,
        point_slots: bool = False,
        prefix_index: bool = False,
    ) -> tuple[str, bytes]:
        rid = _rp_id(run_id)
        query = {
            "prefix": prefix,
            "run_id": rid,
            "step_idx": _opt(step_idx, int),
            "cold": _bs(cold),
            "zero_ram": _bs(zero_ram),
        }
        if prefix_index:
            query["prefix_index"] = "true"
        if point_slots:
            query["point_slots"] = "true"
        head, _, _ = self._build_req("GET", "/v1/s3/rebuild", accept=_Octet, query=query)
        return rid, head

    @staticmethod
    def _rebuild_result(
        rid: str,
        h: Mapping[str, str],
        body: bytearray,
        verify: _OptB,
        t0: float,
    ) -> S3RebuildResult:
        tc = _hdr_int(h, "x-maxq-token-count", req=True)
        merkle = h.get("x-maxq-merkle-root", "")
        tb3 = h.get("x-maxq-tokens-blake3", "").strip()
        _chk(len(body) == tc * 4, f"S3 rebuild len {len(body)} != {tc * 4}", CorruptionError)
        if True if verify is None else bool(verify):
            _chk(bool(tb3), "S3 rebuild missing x-maxq-tokens-blake3", IntegrityError)
            tv: Any = (
                memoryview(body).cast(_U32_CODE)
                if sys.byteorder == "little"
                else S3RebuildResult(rid, tc, 0, body, merkle, 0, 0, 0.0).tokens_array
            )
            digest = hash_tokens_blake3(tv)
            _chk(digest.hex() == tb3.lower(), "S3 rebuild BLAKE3 merkle mismatch", IntegrityError)
        return S3RebuildResult(
            rid,
            tc,
            _hdr_int(h, "x-maxq-step-count"),
            body,
            merkle,
            _hdr_int(h, "x-maxq-s3-requests"),
            _hdr_int(h, "x-maxq-server-us"),
            (time.perf_counter() - t0) * 1e3,
        )

    def s3_rebuild(
        self,
        prefix: str,
        run_id: RunIdLike,
        step_idx: _OptI = None,
        *,
        cold: bool = True,
        zero_ram: bool = False,
        verify: _OptB = None,
        point_slots: bool = False,
        prefix_index: bool = False,
    ) -> S3RebuildResult:
        """Rebuild through a step. With zero_ram, point_slots predicts an optional prebuilt slot beside the
        fresh manifest read. Use prefix_index instead for a snapshot built with index-prefixes.
        Missing or stale projections require ordinary replay and cannot change the answer."""
        t0 = time.perf_counter()
        rid, head = self._rebuild_head(prefix, run_id, step_idx, cold, zero_ram, point_slots, prefix_index)
        _, _, h, _, body, _ = self._send("GET", "/v1/s3/rebuild", head, None, stream=False)
        return self._rebuild_result(rid, h, body, verify, t0)

    def s3_rebuild_many(
        self,
        prefix: str,
        targets: Sequence[RunIdLike | tuple[RunIdLike, _OptI]],
        *,
        cold: bool = True,
        zero_ram: bool = False,
        verify: _OptB = None,
        pipeline: _OptB = None,
    ) -> list[S3RebuildResult]:
        """`s3_rebuild` for many targets (a run id, or a `(run_id, step_idx)` pair), results in target order.

        The default uses the batch endpoint. For older servers, explicitly pass `pipeline=True` for HTTP/1.1
        pipelining or `pipeline=False` to issue one GET at a time.

        A selected zero-RAM stream can carry up to 65,535 targets; other requests carry up to 4,096. The server reads in
        bounded waves at one snapshot, and returns each run's tokens with the Merkle root
        and token BLAKE3 a single rebuild returns. Each result is verified exactly as by `s3_rebuild`, and its
        `wall_ms` counts from the start of the call. A batch's object-store request count is reported on its first
        result (the others carry 0), so the results' `s3_requests` sum to what the call cost. Errors are the ones
        `s3_rebuild` raises; a run that does not exist fails the whole call with `NotFoundError`.
        """
        t0 = time.perf_counter()
        specs = [(t[0], t[1]) if isinstance(t, tuple) else (t, None) for t in targets]
        if pipeline is not None:
            built = [self._rebuild_head(prefix, r, si, cold, zero_ram) for r, si in specs]
            got = self._pipelined([h for _, h in built], None) if pipeline else [None] * len(built)
            out = []
            for (rid, _), (r, si), g in zip(built, specs, got):
                if g is None:
                    out.append(self.s3_rebuild(prefix, r, si, cold=cold, zero_ram=zero_ram, verify=verify))
                else:
                    out.append(self._rebuild_result(rid, g[0], g[1], verify, t0))
            return out
        if not specs:
            return []
        # Large batches travel as a few concurrent requests on separate connections: receiving, page-faulting and
        # verifying a reply is per-connection work, and the server decodes and encodes the parts in parallel too.
        # A zero-RAM request opens its own catalog; concurrent warm misses can race to fetch
        # the same capsule. Keep both together so the server coalesces reads across targets.
        lanes = max(1, min(_REBUILD_LANES, len(specs) // _REBUILD_LANE_MIN)) if cold and not zero_ram else 1
        if zero_ram and len(specs) <= 65535 and self._selection_routes:
            key = (prefix, len(specs), _rp_id(specs[0][0]), _rp_id(specs[-1][0]))
            hint = self._selection_routes.get(key)
            if hint is not None:
                return self._rebuild_batch(prefix, specs, cold, zero_ram, verify, t0, hint)
        step = min(_REBUILD_BATCH_MAX, -(-len(specs) // lanes))
        parts = [specs[at : at + step] for at in range(0, len(specs), step)]
        if len(parts) <= 1:
            return [r for p in parts for r in self._rebuild_batch(prefix, p, cold, zero_ram, verify, t0)]
        with ThreadPoolExecutor(min(len(parts), _REBUILD_LANES)) as pool:
            done = pool.map(lambda p: self._rebuild_batch(prefix, p, cold, zero_ram, verify, t0), parts)
            return [r for got in done for r in got]

    def _rebuild_batch(
        self,
        prefix: str,
        specs: Sequence[tuple[RunIdLike, _OptI]],
        cold: bool,
        zero_ram: bool,
        verify: _OptB,
        t0: float,
        hint: dict[str, Any] | None = None,
    ) -> list[S3RebuildResult]:
        rids = [_rp_id(r) for r, _ in specs]
        body = {
            "prefix": prefix,
            "targets": [_omit({"run_id": rid, "step_idx": _opt(si, int)}) for rid, (_, si) in zip(rids, specs)],
            "cold": bool(cold),
            "zero_ram": bool(zero_ram),
        }
        path = "/v1/s3/rebuild-batch"
        if hint is not None:
            body["replay_hint"] = hint
        extra = {"x-maxq-mqbw-version": "2"} if len(rids) > 512 or hint is not None else None
        head, payload, _ = self._build_req("POST", path, json_body=body, accept=_Octet, extra_headers=extra)
        conn, _, h, keep, framing, _ = self._send("POST", path, head, payload, stream=True)
        done = False
        try:
            if h.get("x-maxq-format") == "mqbw-v2":
                chunks = self._stream_parts(conn, framing, _CHUNK_SIZE, h)
                result = self._rebuild_waves(chunks, rids, verify, t0)
            else:
                kind, n = framing
                _chk(kind == _FIXED, "S3 rebuild batch without Content-Length", CorruptionError)
                result = self._decode_batch(self._read_pages(conn, n, h), h, rids, verify, t0)
            done = True
            return result
        except OSError as exc:
            raise TransportError(f"HTTP batch read error: {_timeout_err(exc)}") from exc
        finally:
            self._rel(conn, done and keep)

    def _rebuild_waves(
        self, chunks: Iterator[bytes], rids: list[str], verify: _OptB, t0: float
    ) -> list[S3RebuildResult]:
        """Receive one snapshot in bounded MQRB windows. Never return a partial or unverified result."""
        tail = memoryview(b"")

        def take(n: int) -> memoryview:
            nonlocal tail
            # Only allocate a contiguous destination within the transport's normal allocation limit.
            buf = memoryview(bytearray(n)) if n <= _MAX_PREALLOC else None
            parts = []
            pos = 0
            while pos < n:
                if not tail:
                    piece = next(chunks, None)
                    _chk(piece, "truncated MQBW stream", CorruptionError)
                    tail = memoryview(piece)
                count = min(n - pos, len(tail))
                if buf is None:
                    parts.append(tail[:count])
                else:
                    buf[pos : pos + count] = tail[:count]
                pos += count
                tail = tail[count:]
            return buf if buf is not None else memoryview(b"".join(parts))

        order = struct.unpack(f"<{len(rids)}H", take(2 * len(rids)))
        _chk(sorted(order) == list(range(len(rids))), "invalid MQBW permutation", CorruptionError)
        rids = [rids[i] for i in order]
        out = []
        while True:
            length = struct.unpack("<Q", take(8))[0]
            if not length:
                break
            _chk(length >= _MQRB_HEAD, "short MQBW window", CorruptionError)
            raw = take(length)
            count = struct.unpack_from("<I", raw, 8)[0]
            _chk(0 < count <= len(rids) - len(out), "invalid MQBW count", CorruptionError)
            part = rids[len(out) : len(out) + count]
            out.extend(self._decode_batch(raw, {}, part, verify, t0))
        reqs, sus, status, size = struct.unpack("<QQII", take(24))
        error = bytes(take(size)) if size else b""
        _chk(not tail and next(chunks, None) is None, "trailing MQBW bytes", CorruptionError)
        if status >= 400:
            self._raise_for_status(status, {}, error)
        _chk(status == 200 and not size and len(out) == len(rids), "invalid MQBW totals", CorruptionError)
        wall = (time.perf_counter() - t0) * 1e3
        out = [r for _, r in sorted(zip(order, out))]
        return [r._replace(s3_requests=reqs if not i else 0, server_us=sus, wall_ms=wall) for i, r in enumerate(out)]

    @staticmethod
    def _decode_batch(
        raw: memoryview, h: Mapping[str, str], rids: list[str], verify: _OptB, t0: float
    ) -> list[S3RebuildResult]:
        mv = raw
        _chk(len(raw) >= _MQRB_HEAD and bytes(mv[:4]) == b"MQRB", "S3 rebuild batch: not an MQRB body", CorruptionError)
        ver, n = struct.unpack_from("<II", raw, 4)
        _chk(ver == 1 and n == len(rids), f"S3 rebuild batch: version {ver}, {n} runs", CorruptionError)
        recs = []
        off = _MQRB_HEAD
        for _ in rids:
            _chk(off + _MQRB_REC <= len(raw), "S3 rebuild batch: truncated record", CorruptionError)
            tc, steps = struct.unpack_from("<QI", raw, off)
            head = off
            off += _MQRB_REC
            end = off + tc * 4
            _chk(end <= len(raw), f"S3 rebuild len {len(raw) - off} < {tc * 4}", CorruptionError)
            recs.append((tc, steps, head, mv[off:end]))
            off = end
        _chk(off == len(raw), f"S3 rebuild batch: {len(raw) - off} bytes after the last run", CorruptionError)
        if True if verify is None else bool(verify):
            for _, _, head, toks in recs:
                digest = hash_tokens_blake3(
                    toks.cast(_U32_CODE) if sys.byteorder == "little" else _u32_array_from_le_bytes(toks)
                )
                _chk(digest == mv[head + 48 : head + 80], "S3 rebuild BLAKE3 merkle mismatch", IntegrityError)
        reqs = _hdr_int(h, "x-maxq-s3-requests")
        sus = _hdr_int(h, "x-maxq-server-us")
        wall = (time.perf_counter() - t0) * 1e3
        out = []
        for i, (rid, (tc, steps, head, toks)) in enumerate(zip(rids, recs)):
            merkle = bytes(mv[head + 16 : head + 48]).hex()
            out.append(S3RebuildResult(rid, tc, steps, toks, merkle, reqs if i == 0 else 0, sus, wall))
        return out

    def s3_export(self, prefix: str, *, max_capsules: _OptI = None) -> S3ExportResult:
        """Every run's tokens in export order, with `cu_seqlens` marking the run boundaries."""
        return self._export(prefix, max_capsules, None)

    def s3_export_into(self, prefix: str, out: Any, *, max_capsules: _OptI = None) -> S3ExportResult:
        """Like `s3_export`, but places the tokens in the caller's writable buffer `out` (little-endian u32 slots, for
        example a reused `bytearray` or NumPy array). A buffer kept across exports is already resident, so repeat
        exports skip its page faults. The result's token view aliases `out`. Raises `InvalidInputError` when `out`
        is too small for the export."""
        return self._export(prefix, max_capsules, out)

    def _export(self, prefix: str, max_capsules: _OptI, out: Any) -> S3ExportResult:
        t0 = time.perf_counter()
        path = "/v1/s3/export"
        query = {
            "prefix": prefix,
            "max_capsules": _opt(max_capsules, int),
        }
        head, _, _ = self._build_req("GET", path, query=query, accept=_Octet, extra_headers={_STATUS: "v1"})

        def read(conn: _Conn, n: int, h: Mapping[str, str]) -> tuple[int, int, array.array[int], memoryview]:
            return self._read_export_tokens(conn, n, out)

        h, (nr, ntok, cu, tok_mv) = self._recv_fixed("GET", path, head, None, read)
        return S3ExportResult(
            nr,
            ntok,
            cu,
            tok_mv,
            _hdr_int(h, "x-maxq-s3-bytes-read"),
            _hdr_int(h, "x-maxq-server-us"),
            (time.perf_counter() - t0) * 1e3,
        )

    def _recv_fixed(
        self,
        method: str,
        path: str,
        head: bytes,
        payload: Any,
        read: Callable[[_Conn, int, Mapping[str, str]], _T],
    ) -> tuple[dict[str, str], _T]:
        """Send a request whose success body has a Content-Length and let `read(conn, length, headers)` receive
        exactly that body; errors and retries are those of `_send`."""
        conn, _, h, ka, framing, _ = self._send(method, path, head, payload, stream=True)
        done = False
        try:
            kind, n = framing
            if _STATUS in h:
                src = _ExportReader(conn, self._stream_parts(conn, framing, _CHUNK_SIZE, h))
                got = read(src, _export_length(h), h)
                src.finish()
                done = True
                return h, got
            _chk(kind == _FIXED, f"{method} {path}: response without Content-Length", CorruptionError)
            suffix = h.get("x-maxq-usage") == "suffix-v1"
            got = read(conn, n, h)
            if suffix:
                tail = bytearray(_USAGE.size)
                conn.read_into(memoryview(tail))
            done = True
        except OSError as exc:
            err = _timeout_err(exc)
            raise TransportError(f"HTTP read error ({method} {path}): {err}") from err
        finally:
            self._rel(conn, done and ka)
        return h, got

    @staticmethod
    def _read_pages(conn: _Conn, n: int, _: Mapping[str, str]) -> memoryview:
        body = memoryview(bytearray(n))
        conn.read_into(body)
        return body

    @staticmethod
    def _export_dst(out: Any, ntok: int) -> memoryview:
        """Where `ntok` exported tokens go: the first `ntok * 4` bytes of `out`, or a fresh buffer."""
        if out is None:
            return memoryview(bytearray(ntok * 4))
        dst = memoryview(out).cast("B")
        _chk(len(dst) >= ntok * 4, f"buffer holds {len(dst) // 4} tokens, export has {ntok}", InvalidInputError)
        return dst[: ntok * 4]

    def _read_export_tokens(self, conn: _Conn, n: int, out: Any) -> tuple[int, int, array.array[int], memoryview]:
        """A decoded-token export body: u32 run count, `cu_seqlens`, then the tokens."""
        _chk(n >= 8, "truncated S3 export header", CorruptionError)
        nr_buf = bytearray(4)
        conn.read_into(memoryview(nr_buf))
        nr = struct.unpack_from("<I", nr_buf, 0)[0]
        cu_bytes = (nr + 1) * 4
        # The declared length bounds the run count before anything is allocated for it.
        _chk(n >= 4 + cu_bytes, "truncated S3 export cu_seqlens", CorruptionError)
        cu = array.array(_U32_CODE, bytes(cu_bytes))
        conn.read_into(memoryview(cu).cast("B"))
        if sys.byteorder != "little":
            cu.byteswap()
        ntok = int(cu[-1])
        _chk(cu[0] == 0, "corrupt S3 export cu_seqlens", CorruptionError)
        left = n - 4 - cu_bytes
        _chk(left == ntok * 4, f"S3 export body {left} != {ntok * 4} token bytes", CorruptionError)
        tok_mv = self._export_dst(out, ntok)
        conn.read_into(tok_mv)
        return nr, ntok, cu, tok_mv

    def s3_export_runs(self, prefix: str, *, max_capsules: _OptI = None) -> Iterator[bytes]:
        """Yield each run as little-endian u32 tokens, including for exports exceeding 2**32 tokens.

        Exhaust the iterator to validate the stream totals, or close it when stopping early.
        Discard partial output on error.
        """
        path = "/v1/s3/export"
        query = {"prefix": prefix, "max_capsules": _opt(max_capsules, int), "stream": "true"}
        head, _, _ = self._build_req("GET", path, query=query, accept=_Octet, extra_headers={_STATUS: "v1"})
        stream = self._run_stream("GET", path, head, None)
        try:
            yield from stream
        finally:
            stream.close()

    def s3_export_selected(
        self,
        prefix: str,
        *,
        datasets: Sequence[str] | None = None,
        reward_min: _OptF = None,
        reward_max: _OptF = None,
        cold: bool = False,
        zero_ram: bool = False,
    ) -> Iterator[tuple[str, bytes]]:
        """Yield matching (run id, little-endian u32 tokens) in physical export order from one snapshot.

        Filters have the semantics of `s3_select`. Requires both namespace read and training export.
        The client receives entire touched capsules, including nonmatches. Authorization and usage
        cover all transmitted runs. Exhaust to verify totals, or close when stopping early.
        """
        _chk(not isinstance(datasets, str), "datasets must be a sequence of dataset ids, not one string")
        body = {
            "prefix": prefix,
            "datasets": _opt(datasets, list),
            "reward_min": _opt(reward_min, float),
            "reward_max": _opt(reward_max, float),
            "cold": cold,
            "zero_ram": zero_ram,
        }
        path = "/v1/s3/export"
        headers = {_STATUS: "v1"}
        head, payload, _ = self._build_req("POST", path, json_body=_omit(body), accept=_Octet, extra_headers=headers)
        yield from self._run_stream("POST", path, head, payload)

    def _run_stream(
        self,
        method: str,
        path: str,
        head: bytes,
        payload: Any,
    ) -> Iterator[Any]:
        conn, _, h, ka, framing, _ = self._send(method, path, head, payload, stream=True)
        done = False
        try:
            size = _hdr_int(h, "x-maxq-selection-bytes")
            _chk(
                (44 <= size <= _MAX_PREALLOC) if method == "POST" else size == 0,
                "invalid selection length",
                CorruptionError,
            )
            _chk(h.get("x-maxq-format") == "mqex-v1-stream", "expected MQEX v1 stream", CorruptionError)
            runs = _hdr_int(h, "x-maxq-expected-runs", req=True)
            tokens = _hdr_int(h, "x-maxq-expected-tokens", req=True)
            parts = (
                conn.iter_body(*framing, _CHUNK_SIZE)
                if framing[0] == _FIXED and _STATUS not in h
                else self._stream_parts(conn, framing, _CHUNK_SIZE, h)
            )
            selection = bytearray()
            if size:
                selection, parts = _split_selection(parts, size)
            records = _mqex_runs(parts, runs, tokens)
            try:
                if size:
                    yield from _selected_records(selection, records)
                else:
                    yield from records
            finally:
                records.close()
            done = True
        except OSError as exc:
            raise TransportError(f"HTTP stream read error ({method} {path}): {_timeout_err(exc)}") from exc
        finally:
            try:
                if done and _STATUS not in h and framing[0] == _FIXED and h.get("x-maxq-usage") == "suffix-v1":
                    done = False
                    tail = bytearray(_USAGE.size)
                    conn.read_into(memoryview(tail))
                    done = True
            finally:
                self._rel(conn, done and ka)

    def s3_export_iter(
        self, prefix: str, *, max_capsules: _OptI = None, chunk_size: int = _CHUNK_SIZE
    ) -> Iterator[bytes]:
        return self._request_stream(
            "GET",
            "/v1/s3/export",
            accept=_Octet,
            extra_headers={_STATUS: "v1"},
            chunk_size=chunk_size,
            query={"prefix": prefix, "max_capsules": _opt(max_capsules, int)},
        )

    def s3_fork(self, prefix: str, forks: Sequence[_Map], *, lock_free: _OptB = None) -> dict[str, Any]:
        """Commit forks atomically: all of `forks` or none, each child resolving to its parent's token prefix.

        A new edge to an existing catalog run records its generation, not a copy of its tokens.
        A chain inherits that generation. Old edges without generation metadata still follow the ID.
        For an editable parent use fork_run instead.

        Every fork takes the server's one-PUT path whatever its child id; `lock_free` is accepted for older
        servers and ignored by current ones.
        """
        return self._post(
            "/v1/s3/fork",
            _omit({"prefix": prefix, "forks": [dict(f) for f in forks], "lock_free": _opt(lock_free, bool)}),
        )

    s3_fork_batch = s3_fork

    def s3_prepare_run(self, prefix: str, mqin_data: _BinIn) -> str:
        """Stage one MQIN v1 run. Keep the returned receipt for `s3_publish_prepared`; it is not visible yet."""
        rep = self._post_bin("/v1/s3/prepare", mqin_data, query={"prefix": prefix}, arg="mqin_data")
        return rep["preparation"]

    def s3_prepare_group(self, prefix: str, mqin_data: _BinIn) -> list[str]:
        """Stage 1 to 128 MQIN v1 runs in one durable object. Receipts are in input order.

        Nothing is visible until `s3_publish_prepared` selects some or all of these receipts.
        """
        query = {"prefix": prefix, "group": "true"}
        reply = self._post_bin("/v1/s3/prepare", mqin_data, query=query, arg="mqin_data")
        return reply["preparations"]

    def s3_publish_prepared(self, prefix: str, preparations: Sequence[str]) -> dict[str, Any]:
        """Atomically publish up to 1024 receipts from this namespace. Safe to retry after a lost response."""
        ids = [_rp_id(i) for i in preparations]
        return self._post("/v1/s3/publish", {"prefix": prefix, "preparations": ids})

    def s3_create_keyed(
        self, prefix: str, mqin_data: _BinIn, *, parent_run_id: RunIdLike | None = None, fork_step_idx: _OptI = None
    ) -> dict[str, Any]:
        """Create one immutable point-addressed run from MQIN v1, optionally extending a catalog run.

        Supply both parent and inclusive step to branch. New branches store a commit-order cutoff, not a copy.
        Use server-ordered catalog commits. Keyed ids are separate from catalog ids. Use `s3_rebuild_keyed` to read
        them; they do not participate in catalog scans, search or export. Repeating identical input is safe.
        """
        _chk((parent_run_id is None) == (fork_step_idx is None), "branch requires both parent and step")
        query: dict[str, Any] = {"prefix": prefix}
        if parent_run_id is not None:
            query.update(parent_run_id=_rp_id(parent_run_id), fork_step_idx=fork_step_idx)
        return self._post_bin("/v1/s3/keyed", mqin_data, query=query, arg="mqin_data")

    def s3_rebuild_keyed(self, prefix: str, run_id: RunIdLike, step_idx: _OptI = None) -> S3RebuildResult:
        """Rebuild a keyed run, including its parent prefix, directly from storage. Verify the token BLAKE3."""
        t0 = time.perf_counter()
        rid = _rp_id(run_id)
        query = _omit({"prefix": prefix, "run_id": rid, "step_idx": step_idx})
        _, h, body = self._request_raw("GET", "/v1/s3/keyed", query=query, accept=_Octet)
        return self._rebuild_result(rid, h, body, True, t0)

    def s3_keyed_metadata(self, prefix: str, run_id: RunIdLike) -> dict[str, Any]:
        """The stored dataset, reward and per-token training mask of a keyed run."""
        return self._get("/v1/s3/keyed", {"prefix": prefix, "run_id": _rp_id(run_id), "metadata": "true"})

    def s3_fork_run(
        self,
        prefix: str,
        parent_run_id: RunIdLike,
        *,
        fork_step_idx: int = 0,
        fork_token_len: int = 0,
        child_run_id: _OptRid = None,
        lock_free: _OptB = None,
    ) -> dict[str, Any]:
        return self.s3_fork(
            prefix,
            [
                _omit(
                    {
                        "parent_run_id": _rp_id(parent_run_id),
                        "fork_step_idx": int(fork_step_idx),
                        "fork_token_len": int(fork_token_len),
                        "child_run_id": _opt(child_run_id, _rp_id),
                    }
                )
            ],
            lock_free=lock_free,
        )

    def s3_stats(self, prefix: str) -> dict[str, Any]:
        return self._get("/v1/s3/stats", query={"prefix": prefix})

    def s3_list_runs(self, prefix: str, *, after: _OptRid = None, limit: _OptI = None) -> dict[str, Any]:
        """One page of the namespace's run ids (ascending); pass `next_after` back as `after` for the next page."""
        return self._get(
            "/v1/s3/runs", query=_omit({"prefix": prefix, "after": _opt(after, _rp_id), "limit": _opt(limit, int)})
        )

    def s3_run_ids(self, prefix: str, *, page_size: int = 10_000) -> list[str]:
        """Every run id in the namespace (catalog, pending commits and forks), ascending."""
        _chk(page_size >= 1, "page_size >= 1 required")
        out: list[str] = []
        after: str | None = None
        while True:
            page = self.s3_list_runs(prefix, after=after, limit=page_size)
            out.extend(format_run_id(r) for r in page["run_ids"])
            after = page.get("next_after")
            if after is None:
                return out

    def s3_select(
        self,
        prefix: str,
        *,
        datasets: Sequence[str] | None = None,
        reward_min: _OptF = None,
        reward_max: _OptF = None,
        group_id: _OptI = None,
        policy_version: _OptI = None,
        after: _OptRid = None,
        limit: _OptI = None,
        cold: bool = False,
        zero_ram: bool = False,
        as_bitmap: bool = False,
    ) -> dict[str, Any]:
        """Ids (ascending, under "run_ids") of the runs whose stored dataset is one of `datasets` (any when None) and
        whose reward lies in [`reward_min`, `reward_max`]. Bounds compare in float32, the precision rewards are stored
        in; a run stored without a reward matches only when neither bound is given, and fork children carry no
        metadata of their own, so they never match. `group_id` and `policy_version` match stored integers exactly
        (zero for legacy rows without those fields). All predicates are combined with AND.

        `limit` returns up to 100000 matches per page. Pass the returned `next_after` as `after` until it is None.
        Each page reads a snapshot, not a cursor pinned across writes. The response includes the selection `plan`,
        `reason`, `s3_requests` and `s3_bytes_read` on current servers. When `as_bitmap=True`, returns compact
        MQSL v2 bitmap/span pages under `"pages"` and `"total_matches"` without allocating per-run UUID strings."""
        _chk(not isinstance(datasets, str), "datasets must be a sequence of dataset ids, not one string")
        if group_id is not None:
            _chk_u32(group_id, "group_id")
        if policy_version is not None:
            _chk(type(policy_version) is int and 0 <= policy_version < 1 << 64, "policy_version must be u64")
        if limit is not None:
            _chk(type(limit) is int and 1 <= limit <= 100_000, "limit must be in 1..100000")
        body = {
            "group_id": group_id,
            "policy_version": policy_version,
            "after": _opt(after, format_run_id),
            "limit": limit,
            "prefix": prefix,
            "datasets": _opt(datasets, list),
            "reward_min": _opt(reward_min, float),
            "reward_max": _opt(reward_max, float),
            "cold": cold,
            "zero_ram": zero_ram,
        }
        if as_bitmap:
            t0 = time.perf_counter()
            v2_accept = f"{_MQSL_V2_MIME}, application/json"
            _, rh, raw = self._request_raw(
                "POST", "/v1/s3/select", json_body=_omit(body), extra_headers={"Accept": v2_accept}
            )
            ct = rh.get("content-type", "").split(";", 1)[0].strip().lower()
            if ct == _MQSL_V2_MIME:
                result = _decode_mqsl_v2(raw, "POST /v1/s3/select", as_bitmap=True)
            else:
                d = _parse_json(raw, "POST /v1/s3/select")
                result = dict(d) if isinstance(d, Mapping) else {"result": d}
                result.setdefault("pages", [])
                result.setdefault("total_matches", len(result.get("run_ids", ())))
            result["wall_ms"] = (time.perf_counter() - t0) * 1e3
            if any(x is not None for x in (group_id, policy_version, after, limit)):
                _chk(result.get("selection_version") == 2, "server does not support training predicates or paging")
            result.pop("replay_hint", None)
            return result
        extra = None
        result = self._post("/v1/s3/select", _omit(body), extra_headers=extra, timed=True)
        if any(x is not None for x in (group_id, policy_version, after, limit)):
            _chk(result.get("selection_version") == 2, "server does not support training predicates or paging")
        hint = result.pop("replay_hint", None)
        ids = result["run_ids"]
        if hint is not None and 0 < len(ids) <= 65535:
            # One bounded routing hint, not a reader or a token cache. Another thread can replace it:
            # the server checks the entire ordered id list against a freshly authenticated snapshot.
            routes = {(prefix, len(ids), ids[0], ids[-1]): hint}
            for i in range(0, len(ids), _REBUILD_BATCH_MAX):
                end = min(i + _REBUILD_BATCH_MAX, len(ids))
                routes[prefix, end - i, ids[i], ids[end - 1]] = hint
            self._selection_routes = routes
        return result

    def s3_search_vector_approx(
        self,
        prefix: str,
        vector: Sequence[float],
        *,
        top_k: int = 10,
        nprobe: int = 16,
        cold: bool = True,
        zero_ram: bool = False,
    ) -> dict[str, Any]:
        """Probe nprobe partitions globally, extending to fill top_k. Scores are exact.

        Clustered indexes rank cells across the whole snapshot and probe each selected cell in full.
        Other paged indexes can use an exact scan to reduce bytes or rounds when nprobe covers top_k or all
        partitions.
        Default recall@10 regression bound on the real-token suite: mean >= 0.95, minimum >= 0.8.
        This is empirical, not a guarantee for other queries, data or probe budgets. For exact
        neighbors use s3_search(mode="vector"), even with nprobe=1."""
        if nprobe < 1:
            raise ValueError("nprobe must be positive")
        body = {
            "mode": "vector",
            "prefix": prefix,
            "top_k": int(top_k),
            "nprobe": int(nprobe),
            "cold": bool(cold),
            "zero_ram": bool(zero_ram),
            "vector": [float(x) for x in vector],
        }
        return self._post("/v1/s3/search-approx", body, timed=True)

    def s3_search(
        self,
        prefix: str,
        *,
        mode: str,
        vector: _OptSF = None,
        keywords: _OptSI = None,
        prefix_tokens: _OptSI = None,
        top_k: int = 10,
        nprobe: int = 8,
        cold: bool = True,
        zero_ram: bool = False,
        binary: _OptB = None,
    ) -> dict[str, Any]:
        nm = mode.strip().lower()
        mc = _MQSQ_MODES.get(nm)
        if mc is not None and (binary is True or (binary is None and self._s3_search_binary is not False)):
            payload = _encode_mqsq_v1(
                prefix,
                mc,
                cold=bool(cold),
                zero_ram=bool(zero_ram),
                top_k=top_k,
                nprobe=nprobe,
                vector=vector if nm == "vector" else None,
                tokens=(keywords if nm == "keyword" else prefix_tokens) if nm in ("keyword", "prefix") else None,
            )
            t0 = time.perf_counter()
            try:
                _, h, raw = self._request_raw(
                    "POST",
                    "/v1/s3/search",
                    raw_body=payload,
                    content_type=_Octet,
                    accept=_Octet,
                    extra_headers=_MQSR_ACCEPT,
                )
                return self._search_result(h, raw, prefix, nm, (time.perf_counter() - t0) * 1e3)
            except MaxQError as exc:
                fb = binary is None and (
                    exc.status_code == 415
                    or (self._s3_search_binary is None and (exc.status_code == 400 or isinstance(exc, TransportError)))
                )
                if not fb:
                    raise
                self._s3_search_binary = False
        return self._post(
            "/v1/s3/search",
            _omit(
                {
                    "prefix": prefix,
                    "mode": mode,
                    "top_k": int(top_k),
                    "nprobe": int(nprobe),
                    "cold": bool(cold),
                    "zero_ram": True if zero_ram else None,
                    "vector": [float(x) for x in vector] if vector is not None else None,
                    "keywords": [int(x) for x in keywords] if keywords is not None else None,
                    "prefix_tokens": [int(x) for x in prefix_tokens] if prefix_tokens is not None else None,
                }
            ),
            timed=True,
        )

    def _search_result(
        self, h: Mapping[str, str], raw: bytearray, prefix: str, mode: str, wall_ms: float
    ) -> dict[str, Any]:
        if raw[:4] == _MQSR_MAGIC:
            self._s3_search_binary = True
            return _decode_mqsr(raw, prefix=prefix, mode=mode, wall_ms=wall_ms)
        if "json" in h.get("content-type", "").lower():
            return _json_dict(raw, "POST /v1/s3/search", wall_ms)
        raise CorruptionError("unexpected response from binary /v1/s3/search")

    def s3_search_many(
        self,
        prefix: str,
        queries: Sequence[_Map],
        *,
        top_k: int = 10,
        nprobe: int = 8,
        cold: bool = True,
        zero_ram: bool = False,
        pipeline: bool = True,
    ) -> list[dict[str, Any]]:
        """`s3_search` for many queries, results in query order.

        Each query is a mapping with `mode` ("vector", "keyword" or "prefix") and its input (`vector`, `keywords`
        or `prefix_tokens`); `top_k` and `nprobe` may be overridden per query. Searches are read-only, so the binary
        requests are pipelined on one keep-alive connection. Each `wall_ms` counts from the start of the batch. A
        query whose pipelined response is not a success is redone through `s3_search`, which applies the usual
        retries, JSON fallback and errors. `pipeline=False` sends the queries one at a time, for paths through
        proxies that mishandle HTTP/1.1 pipelining.
        """
        t0 = time.perf_counter()
        modes = [str(q["mode"]).strip().lower() for q in queries]
        reqs: list[bytes] = []
        if pipeline and self._s3_search_binary is not False and all(m in _MQSQ_MODES for m in modes):
            for q, m in zip(queries, modes):
                payload = _encode_mqsq_v1(
                    prefix,
                    _MQSQ_MODES[m],
                    cold=bool(cold),
                    zero_ram=bool(zero_ram),
                    top_k=q.get("top_k", top_k),
                    nprobe=q.get("nprobe", nprobe),
                    vector=q.get("vector") if m == "vector" else None,
                    tokens=q.get("keywords") if m == "keyword" else q.get("prefix_tokens") if m == "prefix" else None,
                )
                head, _, _ = self._build_req(
                    "POST",
                    "/v1/s3/search",
                    raw_body=payload,
                    content_type=_Octet,
                    accept=_Octet,
                    extra_headers=_MQSR_ACCEPT,
                )
                reqs.append(head + payload)
        got = self._pipelined(reqs) if reqs else [None] * len(queries)
        out = []
        for q, m, g in zip(queries, modes, got):
            if g is None:
                kw = {k: q[k] for k in ("vector", "keywords", "prefix_tokens") if q.get(k) is not None}
                out.append(
                    self.s3_search(
                        prefix,
                        mode=m,
                        top_k=q.get("top_k", top_k),
                        nprobe=q.get("nprobe", nprobe),
                        cold=cold,
                        zero_ram=zero_ram,
                        **kw,
                    )
                )
            else:
                out.append(self._search_result(g[0], g[1], prefix, m, (time.perf_counter() - t0) * 1e3))
        return out

    def lcp_query(self, prefix: str, tokens: Sequence[int], *, top_k: int = 10) -> list[LcpMatch]:
        """Exact longest-common-prefix matches from the S3 prefix index, longest first.

        The index stores each run's first 2,048 tokens, so the query is truncated to `S3_PREFIX_SEARCH_MAX_TOKENS`
        and no match is longer than that. Namespaces need a search index (`s3_ingest_mqin(build_search=True)`);
        on a namespace without one (for example one written only by `AgentSession` or `s3_commit_v4`) this raises
        `InvalidInputError`.
        """
        query = [int(t) for t in tokens[:S3_PREFIX_SEARCH_MAX_TOKENS]]
        try:
            res = self.s3_search(prefix, mode="prefix", prefix_tokens=query, top_k=top_k)
        except NotFoundError as exc:
            # Servers before the public not-found message named the index object instead.
            if "no search index" not in exc.message and "router.msr" not in exc.message:
                raise
            raise InvalidInputError(
                f"namespace {prefix!r} has no prefix-search index: lcp needs runs ingested with "
                "s3_ingest_mqin(build_search=True); AgentSession and s3_commit_v4 runs are not indexed",
                code="INVALID_INPUT",
                status_code=exc.status_code,
            ) from exc
        matches = [LcpMatch(format_run_id(h["run_id"]), int(h.get("lcp_len", 0))) for h in res["hits"]]
        kept = [m for m in matches if m.matched_prefix_tokens > 0]
        return sorted(kept, key=operator.attrgetter("matched_prefix_tokens"), reverse=True)

    def lcp(self, prefix: str, tokens: Sequence[int]) -> LcpMatch | None:
        """Best exact prefix match (bounded to 2,048 tokens, see `lcp_query`), or None."""
        matches = self.lcp_query(prefix, tokens, top_k=1)
        return matches[0] if matches else None

    def s3_diff(
        self,
        prefix: str,
        left_run_id: RunIdLike,
        right_run_id: RunIdLike,
        *,
        right_prefix: _OptS = None,
        include_tokens: bool = False,
    ) -> DiffResult:
        """Rebuild two runs from S3 and diff them client-side (first mismatch and the divergent window)."""
        left = self.s3_rebuild(prefix, left_run_id)
        right = self.s3_rebuild(right_prefix if right_prefix is not None else prefix, right_run_id)
        return diff_rebuilt_runs(left, right, include_tokens=include_tokens)

    def s3_pack_tree(
        self,
        prefix: _OptS = None,
        *,
        rollouts: Sequence[_Map] | None = None,
        run_ids: Sequence[RunIdLike] | None = None,
        advantage: str = "grpo",
        eps: float = DEFAULT_GRPO_EPS,
        tokenizer: _OptTok = None,
        r3_num_layers: _OptI = None,
        r3_top_k: _OptI = None,
        r3_num_experts: _OptI = None,
        mqtr_v3: bool = False,
        block_size: int = 128,
        kv_block_size: _OptI = None,
        model_kv_sig_hex: _OptS = None,
        expected_run_seals: Sequence[str] | None = None,
    ) -> TreePackedBatch | MqtrV3Batch:
        body = _omit(
            {
                "advantage": advantage,
                "eps": float(eps),
                "prefix": prefix,
                "run_ids": [_rp_id(r) for r in run_ids] if run_ids is not None else None,
                "rollouts": [dict(r) for r in rollouts] if rollouts is not None else None,
                "tokenizer": tokenizer.to_wire_dict() if tokenizer is not None else None,
                "r3_num_layers": _opt(r3_num_layers, int),
                "r3_top_k": _opt(r3_top_k, int),
                "r3_num_experts": _opt(r3_num_experts, int),
                "mqtr_v3": True if mqtr_v3 else None,
                "block_size": int(block_size) if mqtr_v3 else None,
                "kv_block_size": _opt(kv_block_size, int) if mqtr_v3 else None,
                "model_kv_sig_hex": model_kv_sig_hex if mqtr_v3 else None,
                "expected_run_seals": list(expected_run_seals) if expected_run_seals is not None else None,
            }
        )
        extra = None
        _, rh, raw = self._request_raw(
            "POST", "/v1/s3/rl/pack-tree", json_body=body, accept=_Octet, extra_headers=extra
        )
        ce = rh.get("content-encoding", "").strip().lower()
        _chk(ce in ("", "identity"), "unexpected MQTR encoding", CorruptionError)
        if len(raw) >= 6 and raw[:4] == MQTR_MAGIC and struct.unpack_from("<H", raw, 4)[0] == MQTR_VERSION_V3:
            return decode_mqtr_v3(raw, verify=True)
        return decode_mqtr_v2(raw)

    def plan_training(
        self,
        prefix: str,
        *,
        where: Any = None,
        history: bool = False,
        select: Mapping[str, Any] | None = None,
        search: Mapping[str, Any] | None = None,
        runs_per_batch: int = 32,
        max_tokens_per_batch: int = 65536,
        max_runs: int = 100_000,
        tokenizer: _OptTok = None,
        reuse_history_index: bool = False,
        advantage: str = "grpo",
        grpo_eps: float = DEFAULT_GRPO_EPS,
        block_size: int = 128,
        cold: bool = False,
    ) -> Any:
        """Create a cryptographically pinned TrainingPlan from history, s3_select, s3_search, or bulk where."""
        from .query import Expression
        from .training import HistoryTrainingPlan, TrainingPlan

        HistoryTrainingPlan._check_options(prefix, max_tokens_per_batch, tokenizer)
        _chk(type(runs_per_batch) is int and runs_per_batch > 0, "runs_per_batch must be a positive integer")
        _chk(type(max_runs) is int and 1 <= max_runs <= 100_000, "max_runs must be in 1..100000")
        if history:
            _chk(select is None and search is None, "select and search cannot be combined with history=True")
            _chk(isinstance(where, Expression), "history=True requires a query Expression for where")
            hp = self.history_training_plan(
                prefix,
                where,
                runs_per_batch=runs_per_batch,
                max_runs=max_runs,
                max_tokens_per_batch=max_tokens_per_batch,
                tokenizer=tokenizer,
                reuse_history_index=reuse_history_index,
            )
            return TrainingPlan.from_history(hp)
        modes = sum(x is not None for x in (where, select, search))
        _chk(modes <= 1, "specify at most one of where, select, or search")
        body: dict[str, Any] = {"prefix": prefix, "max_runs": max_runs, "cold": bool(cold)}
        if select is not None:
            _chk(isinstance(select, Mapping), "select must be a mapping")
            sel = dict(select)
            if "datasets" in sel and sel["datasets"] is not None:
                _chk(not isinstance(sel["datasets"], str), "select['datasets'] must be a sequence of dataset ids")
                sel["datasets"] = list(sel["datasets"])
            body["select"] = _omit(sel)
        elif search is not None:
            _chk(isinstance(search, Mapping), "search must be a mapping")
            srch = dict(search)
            if "vector" in srch and srch["vector"] is not None:
                srch["vector"] = [float(x) for x in srch["vector"]]
            if "keywords" in srch and srch["keywords"] is not None:
                srch["keywords"] = [int(x) for x in srch["keywords"]]
            if "prefix_tokens" in srch and srch["prefix_tokens"] is not None:
                srch["prefix_tokens"] = [int(x) for x in srch["prefix_tokens"]]
            body["search"] = _omit(srch)
        elif where is not None:
            _chk(isinstance(where, Expression), "where must be a query Expression")
            body["query"] = {"filter": where.wire, "order": "id", "limit": max_runs}
        resp = self._post("/v1/s3/training/plan", body, timed=True)
        wire_tok = TokenizerSpec.from_wire_dict(resp["tokenizer"])
        if tokenizer is not None:
            _chk(tokenizer.name == wire_tok.name, "tokenizer name differs from namespace manifest")
            pinned_tok = tokenizer
        else:
            pinned_tok = wire_tok
        return TrainingPlan(
            prefix=prefix,
            source=resp["source"],
            run_ids=tuple(resp["run_ids"]),
            run_tokens=tuple(resp["run_tokens"]),
            runs_per_batch=runs_per_batch,
            max_tokens_per_batch=max_tokens_per_batch,
            tokenizer=pinned_tok,
            manifest_epoch=resp["manifest_epoch"],
            manifest_seal=resp["manifest_seal"],
            run_seals=tuple(resp["run_seals"]),
            advantage=advantage,
            grpo_eps=grpo_eps,
            block_size=block_size,
        )

    create_training_plan = plan_training

    def export_plan(
        self,
        plan: Any,
        *,
        rank: int = 0,
        world_size: int = 1,
        start_batch: int = 0,
        include_ordinal: bool = False,
    ) -> Iterator[Any]:
        """Replay a TrainingPlan or HistoryTrainingPlan, yielding verified MQTR batches in exact order."""
        from .training import HistoryTrainingPlan, TrainingPlan

        if isinstance(plan, HistoryTrainingPlan):
            plan = TrainingPlan.from_history(plan)
        _chk(isinstance(plan, TrainingPlan), "expected a TrainingPlan or HistoryTrainingPlan")
        for ordinal, batch in plan.iter_batches(self, rank=rank, world_size=world_size, start_batch=start_batch):
            if include_ordinal:
                yield ordinal, batch
            else:
                yield batch

    export_training_plan = export_plan

    def tcg_ingest(self, prefix: str, sessions: Sequence[_Map], *, compression_level: int = 3) -> dict[str, Any]:
        return self._post(
            "/v1/s3/tcg/ingest",
            {"sessions": list(sessions)},
            query={"prefix": prefix, "compression_level": int(compression_level)},
        )

    def tcg_ingest_bin(
        self, prefix: str, payload: _BinIn, *, compression_level: int = 3, append: bool = False
    ) -> dict[str, Any]:
        return self._post_bin(
            "/v1/s3/tcg/ingest-bin",
            payload,
            arg="payload",
            query={"prefix": prefix, "compression_level": int(compression_level), "append": _bs(append)},
        )

    def tcg_rebuild_call(
        self,
        prefix: str,
        run_id: RunIdLike,
        call_idx: int,
        *,
        cold: bool = True,
        binary: bool = False,
        raw: bool = False,
    ) -> dict[str, Any]:
        """Rebuild one call. With `raw=True` (which implies `binary=True`) the MQTC frame is returned
        undecoded as `frame` (a read-only memoryview over the response body) with its server-side
        `sha256`."""
        rid = _rp_id(run_id)
        q = {"prefix": prefix, "run_id": rid, "call_idx": int(call_idx), "cold": _bs(cold)}
        if not binary and not raw:
            return self._get("/v1/s3/tcg/call", query=q, timed=True)
        t0 = time.perf_counter()
        _, h, body = self._request_raw("GET", "/v1/s3/tcg/call", query=q, accept=_Octet)
        wms = (time.perf_counter() - t0) * 1e3
        if "json" in h.get("content-type", "").lower() and body[:4] != _MQTC_MAGIC:
            return _json_dict(body, "GET /v1/s3/tcg/call", wms)
        mv = memoryview(body).cast("B")
        if raw:
            _chk(len(mv) >= 12 and mv[:4] == _MQTC_MAGIC, "invalid MQTC call frame header", CorruptionError)
            out = {"prefix": prefix, "run_id": rid, "call_idx": int(call_idx), "frame": mv.toreadonly()}
            out["sha256"] = h.get("x-maxq-frame-sha256", "")
        else:
            out = _decode_mqtc_frame_dict(mv, prefix, rid, call_idx)
        return {
            **out,
            "s3_requests": _hdr_int(h, "x-maxq-s3-requests"),
            "s3_rtts": _hdr_int(h, "x-maxq-s3-rtts"),
            "bytes_fetched": _hdr_int(h, "x-maxq-bytes-fetched"),
            "server_us": _hdr_int(h, "x-maxq-server-us"),
            "wall_ms": wms,
        }

    def tcg_lineage(self, prefix: str, run_id: RunIdLike) -> dict[str, Any]:
        return self._get("/v1/s3/tcg/lineage", query={"prefix": prefix, "run_id": _rp_id(run_id)})

    def tcg_query(self, prefix: str, *, cold: bool = True, **kwargs: Any) -> dict[str, Any]:
        return self._post(
            "/v1/s3/tcg/query", {**_build_tcg_query_body(cold=cold, **kwargs), "prefix": prefix}, timed=True
        )

    def ingest_otel(self, prefix: str, otlp_data: Any, *, compression_level: int = 3) -> dict[str, Any]:
        from .otel import otel_to_tcg_sessions

        sessions = otel_to_tcg_sessions(otlp_data)
        _chk(bool(sessions), "no gen_ai spans found")
        return self.tcg_ingest(prefix, sessions, compression_level=compression_level)

    def ingest_atif(self, prefix: str, trajectories: Any, tokenizer: _OptTok = None, *, compression_level: int = 3):
        """With a tokenizer, record a lossless ATIF run; otherwise ingest the graph projection."""
        if tokenizer is not None:
            return self.record_atif(prefix, trajectories, tokenizer)
        from .atif import atif_to_tcg_sessions

        sessions = atif_to_tcg_sessions(trajectories)
        _chk(bool(sessions), "no ATIF steps found")
        return self.tcg_ingest(prefix, sessions, compression_level=compression_level)

    def s3_advantage_recompute(
        self,
        prefix: str,
        *,
        estimator: str = "grpo",
        length_penalty: float = 0.0,
        kl_beta: float = 0.0,
        reward_clip_min: float | None = None,
        reward_clip_max: float | None = None,
        eps: float = 1e-6,
        drop_zero_var: bool = True,
        group_ids: Sequence[int] | None = None,
        datasets: Sequence[str] | None = None,
        policy_min: int | None = None,
        policy_max: int | None = None,
        max_runs: int = 100_000,
        cold: bool = False,
        zero_ram: bool = False,
    ) -> Any:
        """Recompute exact GRPO / Dr.GRPO / RLOO / Reinforce++ advantages with in-storage reward shaping."""
        return PrimitivesClient.s3_advantage_recompute(
            self,
            prefix,
            estimator=estimator,
            length_penalty=length_penalty,
            kl_beta=kl_beta,
            reward_clip_min=reward_clip_min,
            reward_clip_max=reward_clip_max,
            eps=eps,
            drop_zero_var=drop_zero_var,
            group_ids=group_ids,
            datasets=datasets,
            policy_min=policy_min,
            policy_max=policy_max,
            max_runs=max_runs,
            cold=cold,
            zero_ram=zero_ram,
        )

    def s3_entropy_fork_mine(
        self,
        prefix: str,
        *,
        group_ids: Sequence[int] | None = None,
        datasets: Sequence[str] | None = None,
        top_k: int = 32,
        min_nll: float = 0.0,
        min_branch_children: int = 1,
        alpha_surprise: float = 0.5,
        alpha_branch_entropy: float = 0.35,
        alpha_reward_spread: float = 0.15,
        max_runs: int = 10_000,
        cold: bool = False,
        zero_ram: bool = False,
    ) -> Any:
        """Mine top-K high-surprise and high-branching-entropy fork coordinates over stored rollout prefix trees."""
        return PrimitivesClient.s3_entropy_fork_mine(
            self,
            prefix,
            group_ids=group_ids,
            datasets=datasets,
            top_k=top_k,
            min_nll=min_nll,
            min_branch_children=min_branch_children,
            alpha_surprise=alpha_surprise,
            alpha_branch_entropy=alpha_branch_entropy,
            alpha_reward_spread=alpha_reward_spread,
            max_runs=max_runs,
            cold=cold,
            zero_ram=zero_ram,
        )
