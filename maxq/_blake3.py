"""Zero-dependency streaming BLAKE3-256 with optional native acceleration."""

from __future__ import annotations
import array
import struct
import sys
from typing import Iterable

try:
    import blake3 as _pip_blake3  # type: ignore[import-not-found]
except ImportError:
    _pip_blake3 = None  # pragma: no cover
_M32 = 0xFFFFFFFF
_F_START = 1
_F_END = 2
_F_PARENT = 4
_F_ROOT = 8
_IV = (0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19)
_PERM = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
_QR = (
    (0, 4, 8, 12),
    (1, 5, 9, 13),
    (2, 6, 10, 14),
    (3, 7, 11, 15),
    (0, 5, 10, 15),
    (1, 6, 11, 12),
    (2, 7, 8, 13),
    (3, 4, 9, 14),
)
_U16 = struct.Struct("<16I").unpack_from
_P8 = struct.Struct("<8I").pack
_PQ = struct.Struct("<Q").pack
_ZBLK = bytes(64)
_U32 = "I" if array.array("I").itemsize == 4 else "L"


def _rotr(v: int, n: int) -> int:
    return ((v >> n) | (v << (32 - n))) & _M32


def _compress(
    cv: tuple[int, ...] | list[int], words: tuple[int, ...] | list[int], ctr: int, blen: int, fl: int
) -> list[int]:
    st = [*cv, *_IV[:4], ctr & _M32, (ctr >> 32) & _M32, blen, fl]
    msg = list(words)
    m = _M32
    for r in range(7):
        for i, (a, b, c, d) in enumerate(_QR):
            sa = (st[a] + st[b] + msg[2 * i]) & m
            sd = _rotr(st[d] ^ sa, 16)
            sc = (st[c] + sd) & m
            sb = _rotr(st[b] ^ sc, 12)
            sa = (sa + sb + msg[2 * i + 1]) & m
            sd = _rotr(sd ^ sa, 8)
            sc = (sc + sd) & m
            st[a] = sa
            st[b] = _rotr(sb ^ sc, 7)
            st[c] = sc
            st[d] = sd
        if r < 6:
            msg = [msg[p] for p in _PERM]
    return [st[i] ^ st[i + 8] for i in range(8)]


def _pure_blake3_parts(parts: Iterable[bytes | bytearray | memoryview]) -> bytes:
    blk = bytearray(64)
    blen = 0
    ccnt = 0
    bcnt = 0
    cv: tuple[int, ...] | list[int] = _IV
    stack: list[tuple[int, ...] | list[int]] = []

    def push(words: tuple[int, ...]) -> None:
        nonlocal cv, ccnt, bcnt
        cv = _compress(cv, words, ccnt, 64, (_F_START if bcnt == 0 else 0) | (_F_END if bcnt == 15 else 0))
        bcnt += 1
        if bcnt == 16:
            tc = ccnt + 1
            while (tc & 1) == 0:
                cv = _compress(_IV, (*stack.pop(), *cv), 0, 64, _F_PARENT)
                tc >>= 1
            stack.append(cv)
            cv = _IV
            bcnt = 0
            ccnt = ccnt + 1

    for part in parts:
        mv = memoryview(part).cast("B")
        pos = 0
        total = len(mv)
        while pos < total:
            if blen == 64:
                push(_U16(blk, 0))
                blen = 0
            while blen == 0 and (total - pos) > 64:
                push(_U16(mv, pos))
                pos += 64
            take = min(64 - blen, total - pos)
            blk[blen : blen + take] = mv[pos : pos + take]
            blen = blen + take
            pos = pos + take
    blk[blen:] = _ZBLK[: 64 - blen]
    ocv = cv
    ow = _U16(blk, 0)
    oc = ccnt
    ol = blen
    of = (_F_START if bcnt == 0 else 0) | _F_END
    while stack:
        ow = (*stack.pop(), *_compress(ocv, ow, oc, ol, of))
        ocv = _IV
        oc = 0
        ol = 64
        of = _F_PARENT
    return _P8(*_compress(ocv, ow, 0, ol, of | _F_ROOT))


def _pip_parts(parts: Iterable[bytes | bytearray | memoryview]) -> bytes:
    h = _pip_blake3.blake3()
    for p in parts:
        h.update(p)
    return bytes(h.digest())


def blake3_256(data: bytes | bytearray | memoryview) -> bytes:
    return bytes(_pip_blake3.blake3(data).digest()) if _pip_blake3 is not None else _pure_blake3_parts((data,))


def blake3_256_parts(parts: Iterable[bytes | bytearray | memoryview]) -> bytes:
    return _pip_parts(parts) if _pip_blake3 is not None else _pure_blake3_parts(parts)


def hash_with_domain(domain: bytes, data: bytes | bytearray | memoryview) -> bytes:
    return blake3_256_parts((domain, _PQ(len(data)), data))


def hash_tokens_blake3(tokens: Iterable[int]) -> bytes:
    is_le = sys.byteorder == "little" and (
        (isinstance(tokens, array.array) and tokens.typecode == _U32)
        or (isinstance(tokens, memoryview) and tokens.format == _U32)
    )
    if is_le:
        tbuf: array.array[int] | memoryview = tokens  # type: ignore[assignment]
    else:
        arr = array.array(_U32, tokens)
        if sys.byteorder != "little":
            arr.byteswap()
        tbuf = arr
    return blake3_256_parts((b"maxq:chunk:v1", _PQ(len(tbuf)), memoryview(tbuf).cast("B")))
