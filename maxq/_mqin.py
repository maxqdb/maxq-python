"""MQIN v1 bodies cut at run boundaries, so a corpus of any size is ingested as a sequence of bodies the server
accepts.

An MQIN v1 body is an 8-byte header followed by self-delimiting run records; any header plus any run of whole records
is itself a valid body.
"""

from __future__ import annotations
import io
import struct
from typing import Iterator
from .errors import CorruptionError

MQIN_V1_HEADER = b"MQIN\x01\x00\x00\x00"
_U16 = struct.Struct("<H").unpack_from
_U32 = struct.Struct("<I").unpack_from


def is_v1(head: bytes | bytearray | memoryview) -> bool:
    return bytes(head[:8]) == MQIN_V1_HEADER


def record_end(mv: memoryview, at: int) -> int:
    """The end offset of the run record starting at `at`, or -1 when `mv` ends inside it.

    Layout: run id (16), dataset length (u16) and bytes, model length (u16) and bytes, has_reward (u8) and a f32 when
    set, step count (u32), then per step its role (u8), token count (u32) and tokens (4 bytes each).
    """
    n = len(mv)
    p = at + 16
    if p + 2 > n:
        return -1
    p += 2 + _U16(mv, p)[0]
    if p + 2 > n:
        return -1
    p += 2 + _U16(mv, p)[0]
    if p + 1 > n:
        return -1
    p += 5 if mv[p] else 1
    if p + 4 > n:
        return -1
    steps = _U32(mv, p)[0]
    p += 4
    for _ in range(steps):
        if p + 5 > n:
            return -1
        p += 5 + 4 * _U32(mv, p + 1)[0]
    return p if p <= n else -1


def split_v1(mv: memoryview, limit: int) -> list[tuple[int, int]]:
    """Record spans `[start, end)` of the MQIN v1 body `mv`, in order and covering every byte after the header, such
    that the header plus a span is at most `limit` bytes, unless the span is one record that alone is larger. A body
    whose records do not add up to its length is refused before any batch is sent."""
    spans = []
    n = len(mv)
    start = 8
    at = 8
    while at < n:
        end = record_end(mv, at)
        if end < 0:
            raise CorruptionError(f"truncated MQIN v1 run record at byte {at} of {n}")
        if end - start > limit - 8 and at > start:
            spans.append((start, at))
            start = at
        at = end
    spans.append((start, n))
    return spans


def _append(f: io.IOBase, out: bytearray, n: int) -> bool:
    """Appends exactly `n` bytes read from `f` to `out`; False (after appending what there was) at end of stream."""
    while n > 0:
        chunk = f.read(min(n, 1 << 24))
        if not chunk:
            return False
        out += chunk
        n -= len(chunk)
    return True


def _read_record(f: io.IOBase, out: bytearray) -> bool:
    """Appends the next run record of `f` to `out`; False at the end of the stream (with any partial record
    appended)."""
    at = len(out)
    if not _append(f, out, 18):
        return False
    if not _append(f, out, _U16(out, at + 16)[0] + 2):
        return False
    p = len(out)
    if not _append(f, out, _U16(out, p - 2)[0] + 1):
        return False
    if not _append(f, out, (4 if out[-1] else 0) + 4):
        return False
    for _ in range(_U32(out, len(out) - 4)[0]):
        if not _append(f, out, 5):
            return False
        if not _append(f, out, 4 * _U32(out, len(out) - 4)[0]):
            return False
    return True


def read_v1_batches(f: io.IOBase, limit: int) -> Iterator[bytearray]:
    """MQIN v1 bodies of at most `limit` bytes (unless one record alone is larger) read from `f`, positioned after
    its 8-byte header. Memory stays within one batch plus one record. A truncated last record ends the last batch,
    which the server then refuses."""
    batch = bytearray(MQIN_V1_HEADER)
    while True:
        start = len(batch)
        more = _read_record(f, batch)
        if len(batch) > limit and start > 8:
            rec = batch[start:]
            del batch[start:]
            yield batch
            batch = bytearray(MQIN_V1_HEADER) + rec
        if not more:
            break
    if len(batch) > 8:
        yield batch
