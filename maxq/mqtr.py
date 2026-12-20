"""Zero-copy MQTR v1/v2/v3 binary decoders, ctypes DLPack/Arrow views, TreePackedBatch, & RL math."""

from __future__ import annotations
import array
import bisect
import ctypes
import json
import math
import re
import struct
from collections import namedtuple
from typing import Any, Callable, Iterator, Mapping, Sequence
from . import _buffers
from ._blake3 import blake3_256, blake3_256_parts
from .errors import CorruptionError, IntegrityError, InvalidInputError
from .types import (
    ZERO_HASH,
    TokenizerSpec,
    _U32_CODE,
    format_run_id,
    normalize_content_hash,
    parse_run_id_u128,
)

MQTR_MAGIC: bytes = b"MQTR"
MQTR_VERSION = 1
MQTR_VERSION_V2 = 2
MQTR_VERSION_V3 = 3
MQTR_HEADER_LEN = 128
MQTR_V2_HDR = 48
MQTR_V3_HEADER_LEN = 128
MQTR_V3_SECTION_ALIGN = 64
MQTR_V3_DIR_ENTRY_LEN = 32
MQTR_CHECKSUM_LEN = 32
MQTR_SECTION_ALIGN = 8
DEFAULT_GRPO_EPS = 1e-8
MQTR_FLAG_TREE_PACKED = 1
MQTR_FLAG_HAS_R3_ROUTING = 2
MQTR_FLAG_BF16_LOGPROBS = 4
(
    MQTR_V3_FLAG_TREE_PACKED,
    MQTR_V3_FLAG_HAS_R3_ROUTING,
    MQTR_V3_FLAG_HAS_ISOEXEC,
    MQTR_V3_FLAG_HAS_REF_LOGPROBS,
    MQTR_V3_FLAG_HAS_TOPK_DISTILL,
    MQTR_V3_FLAG_HAS_BLOCK_SPARSE,
    MQTR_V3_FLAG_HAS_KV_HINTS,
    MQTR_V3_FLAG_HAS_NODE_ADV_SUM,
    MQTR_V3_FLAG_HAS_GSPO_RATIOS,
    MQTR_V3_FLAG_HAS_ROLLOUT_LP64,
    MQTR_V3_FLAG_KV_HINTS_DEDUP,
) = (1 << i for i in range(11))
_MQTR_V3_ALL_FLAGS = (1 << 11) - 1
_HDR_V1_STRUCT = struct.Struct("<4sHH4I11Q16s")
_HDR_V2_STRUCT = struct.Struct("<4sHH3IHBBQ2IQ")
_HDR_V3_STRUCT = struct.Struct("<4sHHIIIIQHBBHHIHHQQQQQ40s")
_DIR_V3_STRUCT = struct.Struct("<HHIQQ8s")
_PACK_F32 = struct.Struct("<f").pack
_UNPACK_F32 = struct.Struct("<f").unpack
_LE = _buffers._LITTLE_ENDIAN
_F32_MAX = 3.4028234663852886e38
_I32_MAX = 0x7FFFFFFF
_U32_MAX = 0xFFFFFFFF
_I64_MAX = 0x7FFFFFFFFFFFFFFF
_I32 = "i" if array.array("i").itemsize == 4 else "l"
_U64 = _buffers._U64_CODE
_F32 = _buffers._F32_CODE
_F64 = _buffers._F64_CODE
_U16 = _buffers._U16_CODE
_Buf = bytes | bytearray | memoryview
_SF = Sequence[float]
_SI = Sequence[int]
_SecMap = dict[int, tuple[int, int, int]]


def _to_u8(v: Any) -> int:
    return int(v) & 0xFF


def _chk(cond: bool, msg: str, exc: type[Exception] = CorruptionError) -> None:
    if not cond:
        raise exc(msg)


_DTYPE_META: dict[str, tuple[int, int, int, bytes, str, str, str, Callable[[Any], Any]]] = {
    "u32": (1, 32, 4, b"I", _U32_CODE, "<u4", "I", int),
    "i32": (0, 32, 4, b"i", _I32, "<i4", "i", int),
    "u16": (1, 16, 2, b"S", _U16, "<u2", "H", int),
    "u8": (1, 8, 1, b"C", "B", "uint8", "B", _to_u8),
    "f32": (2, 32, 4, b"f", _F32, "<f4", "f", float),
    "f64": (2, 64, 8, b"g", _F64, "<f8", "d", float),
    "u64": (1, 64, 8, b"L", _U64, "<u8", "Q", int),
    "i64": (0, 64, 8, b"l", "q", "<i8", "q", int),
    # Wire logprob dtypes that callers may adopt in place (`decode_mqtr_v3(..., logprobs="wire")`). bf16 is DLPack
    # kDLBfloat (code 4); it has no Arrow C format, so its Arrow export raises. Indexing yields the raw bits.
    "f16": (2, 16, 2, b"e", "e", "<f2", "e", float),
    "bf16": (4, 16, 2, b"", "H", "<u2", "H", int),
}
_COLS1 = (
    ("input_ids", "u32", "tt"),
    ("cu_seqlens", "u32", "bs1"),
    ("loss_mask", "u8", "tt"),
    ("logprobs", "f32", "tt"),
    ("has_logprobs", "u8", "tt"),
    ("rewards", "f32", "bs"),
    ("advantages", "f32", "bs"),
)
_V2_NODE_COLS = (
    ("input_ids", "u32"),
    ("position_ids", "u32"),
    ("euler_tin", "u32"),
    ("euler_tout", "u32"),
    ("parent_idx", "i32"),
    ("branch_weights", "f32"),
)
_V2_RUN_COLS = (("leaf_node_indices", "u32"), ("group_ids", "u32"), ("rewards", "f32"), ("advantages", "f32"))
_V2_ALL_COLS = (
    *_V2_NODE_COLS,
    *_V2_RUN_COLS,
    ("loss_mask", "u8"),
    ("has_logprobs", "u8"),
    ("rollout_logprobs", "f32"),
    ("policy_versions", "u64"),
)


def _clamp_f32(v: float) -> float:
    if not v:
        return 0.0
    return (_F32_MAX if v > 0.0 else -_F32_MAX) if abs(v) > _F32_MAX else _UNPACK_F32(_PACK_F32(v))[0]


_RCB = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_PTR = ctypes.POINTER
_c32 = ctypes.c_int32
_c64 = ctypes.c_int64
_cu64 = ctypes.c_uint64
_cvp = ctypes.c_void_p
_ccp = ctypes.c_char_p


class _DLDev(ctypes.Structure):
    _fields_ = [("device_type", _c32), ("device_id", _c32)]


class _DLDt(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLT(ctypes.Structure):
    _fields_ = [
        ("data", _cvp),
        ("device", _DLDev),
        ("ndim", _c32),
        ("dtype", _DLDt),
        ("shape", _PTR(_c64)),
        ("strides", _PTR(_c64)),
        ("byte_offset", _cu64),
    ]


class _DLMT(ctypes.Structure):
    _fields_ = [("dl_tensor", _DLT), ("manager_ctx", _cvp), ("deleter", _RCB)]


class _ArS(ctypes.Structure):
    _fields_ = [
        ("format", _ccp),
        ("name", _ccp),
        ("metadata", _ccp),
        ("flags", _c64),
        ("n_children", _c64),
        ("children", _cvp),
        ("dictionary", _cvp),
        ("release", _RCB),
        ("private_data", _cvp),
    ]


class _ArA(ctypes.Structure):
    _fields_ = [
        ("length", _c64),
        ("null_count", _c64),
        ("offset", _c64),
        ("n_buffers", _c64),
        ("n_children", _c64),
        ("buffers", _PTR(_cvp)),
        ("children", _cvp),
        ("dictionary", _cvp),
        ("release", _RCB),
        ("private_data", _cvp),
    ]


_py = ctypes.PyDLL(ctypes.pythonapi._name, handle=ctypes.pythonapi._handle)
_LIVE = {}
_DL_NM = _ccp(b"dltensor")
_AS_NM = _ccp(b"arrow_schema")
_AA_NM = _ccp(b"arrow_array")
for _fn_n, _a, _r in (
    ("PyCapsule_New", [_cvp, _ccp, _cvp], ctypes.py_object),
    ("PyCapsule_IsValid", [_cvp, _ccp], ctypes.c_int),
    ("PyCapsule_GetPointer", [_cvp, _ccp], _cvp),
):
    setattr(getattr(_py, _fn_n), "argtypes", _a)
    setattr(getattr(_py, _fn_n), "restype", _r)


def _dl_del_impl(p: int | None) -> None:
    if _LIVE is not None and p is not None:
        _LIVE.pop(p, None)


def _cap_dl_impl(c: int | None) -> None:
    if _LIVE is not None and _py is not None and c is not None and _py.PyCapsule_IsValid(c, _DL_NM):
        p = _py.PyCapsule_GetPointer(c, _DL_NM)
        if p is not None:
            _LIVE.pop(p, None)


def _make_ar_cbs(nm: ctypes.c_char_p, st: Any) -> tuple[Any, Any]:
    def rel(p: int | None) -> None:
        if p is not None and ctypes is not None:
            o = ctypes.cast(p, _PTR(st)).contents
            k = o.private_data
            o.release = _RCB()
            if _LIVE is not None and k is not None:
                _LIVE.pop(k, None)

    def cap(c: int | None) -> None:
        if (
            _LIVE is not None
            and _py is not None
            and ctypes is not None
            and c is not None
            and _py.PyCapsule_IsValid(c, nm)
        ):
            p = _py.PyCapsule_GetPointer(c, nm)
            if p and ctypes.cast(p, _PTR(st)).contents.release:
                rel(p)

    return _RCB(rel), _RCB(cap)


_dl_del = _RCB(_dl_del_impl)
_cap_dl = _RCB(_cap_dl_impl)
_as_rel, _cap_as = _make_ar_cbs(_AS_NM, _ArS)
_aa_rel, _cap_aa = _make_ar_cbs(_AA_NM, _ArA)


def _buf_addr(mv: memoryview) -> int:
    pb = _buffers._PyBuffer()
    _chk(_buffers._py_get_buffer(mv, ctypes.byref(pb), 0) == 0, "PyObject_GetBuffer failed", BufferError)
    addr = int(pb.buf or 0)
    _buffers._py_release_buffer(ctypes.byref(pb))
    return addr


def _make_dlpack_capsule(ptr: int, cnt: int, dt: str, owner: Any, *, dl_device: Any = None) -> Any:
    _chk(dl_device is None or dl_device == (1, 0), f"CPU-only DLPack, got {dl_device}", BufferError)
    code, bits = _DTYPE_META[dt][:2]
    sh = (_c64 * 1)(cnt)
    m = _DLMT(_DLT(ptr, _DLDev(1, 0), 1, _DLDt(code, bits, 1), sh, None, 0), 0, _dl_del)
    m.manager_ctx = addr = ctypes.addressof(m)
    _LIVE[addr] = (owner, sh, m)
    return _py.PyCapsule_New(addr, _DL_NM, ctypes.cast(_cap_dl, _cvp))


def _make_arrow_c_capsules(ptr: int, cnt: int, dt: str, owner: Any) -> tuple[Any, Any]:
    fb = _ccp(_DTYPE_META[dt][3])
    sc = _ArS(fb, None, None, 0, 0, None, None, _as_rel, 0)
    bs = (_cvp * 2)(None, ptr)
    ar = _ArA(cnt, 0, 0, 2, 0, bs, None, None, _aa_rel, 0)
    sa = ctypes.addressof(sc)
    aa = ctypes.addressof(ar)
    sc.private_data = sa
    _LIVE[sa] = (fb, sc)
    ar.private_data = aa
    _LIVE[aa] = (owner, bs, ar)
    return (
        _py.PyCapsule_New(sa, _AS_NM, ctypes.cast(_cap_as, _cvp)),
        _py.PyCapsule_New(aa, _AA_NM, ctypes.cast(_cap_aa, _cvp)),
    )


class ZeroCopyBuffer:
    """Typed zero-copy buffer exposing DLPack and Arrow C Data Interface capsules."""

    __slots__ = ("_mv", "dtype", "_view")

    def __init__(self, buf: _Buf | array.array[Any], dtype: str) -> None:
        _chk(dtype in _DTYPE_META, f"unsupported dtype: {dtype!r}", InvalidInputError)
        self._mv = memoryview(buf).cast("B")
        self.dtype = dtype
        self._view = self._mv if dtype == "u8" else self._mv.cast(_DTYPE_META[dtype][4])

    @property
    def memoryview(self) -> memoryview:
        return self._view

    def __len__(self) -> int:
        return len(self._view)

    def __getitem__(self, idx: Any) -> Any:
        return self._view[idx]

    def __iter__(self) -> Iterator[Any]:
        return iter(self._view)

    def tolist(self) -> list[Any]:
        return self._view.tolist()

    def __dlpack_device__(self) -> tuple[int, int]:
        return (1, 0)

    def __eq__(self, other: object) -> bool:
        return (
            self.dtype == other.dtype and self._view.tolist() == other._view.tolist()
            if isinstance(other, ZeroCopyBuffer)
            else NotImplemented
        )

    def __dlpack__(
        self, *, stream: Any = None, max_version: Any = None, dl_device: Any = None, copy: bool | None = None
    ) -> Any:
        del stream, max_version
        esz = _DTYPE_META[self.dtype][2]
        if copy or self._mv.readonly:
            _chk(copy is not False, "cannot export read-only bytes buffer as mutable dltensor", BufferError)
            mv = memoryview(bytearray(self._mv))
        else:
            mv = self._mv
        addr = _buf_addr(mv)
        _chk(
            not (len(mv) > 0 and esz > 1 and (addr % esz) != 0),
            f"unaligned DLPack buffer for {self.dtype}: addr={addr:#x} % {esz} != 0",
            BufferError,
        )
        return _make_dlpack_capsule(addr, len(mv) // esz, self.dtype, mv, dl_device=dl_device)

    def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]:
        del requested_schema
        _chk(bool(_DTYPE_META[self.dtype][3]), f"no Arrow C format for {self.dtype}", BufferError)
        return _make_arrow_c_capsules(
            _buf_addr(self._mv), len(self._mv) // _DTYPE_META[self.dtype][2], self.dtype, self._mv
        )


def _all_fin32(v: Any) -> bool:
    return all(math.isfinite(float(x)) for x in v)


def _all_fin64(v: Any) -> bool:
    return all(math.isfinite(float(x)) for x in v)


def _bitpack_u32(vals: _SI) -> tuple[bytes, int]:
    bw = max(vals, default=0).bit_length()
    if not bw:
        return b"", 0
    out, acc, bits, mask = bytearray(), 0, 0, (1 << bw) - 1
    for v in vals:
        acc, bits = acc | ((int(v) & mask) << bits), bits + bw
        while bits >= 8:
            out.append(acc & 0xFF)
            acc, bits = acc >> 8, bits - 8
    if bits > 0:
        out.append(acc & 0xFF)
    return bytes(out), bw


def _bitunpack_u16(data: _Buf, bw: int, count: int) -> array.array[int]:
    _chk(0 <= bw <= 32, f"invalid packed bit_width {bw}")
    if count == 0 or bw == 0:
        return array.array("H", (0,)) * count
    out = array.array("H")
    acc = 0
    bits = 0
    idx = 0
    mask = (1 << bw) - 1
    for _ in range(count):
        while bits < bw:
            acc = acc | (data[idx] << bits)
            bits = bits + 8
            idx = idx + 1
        val = acc & mask
        _chk(val <= 0xFFFF, "r3 expert > u16::MAX")
        out.append(val)
        acc = acc >> bw
        bits = bits - bw
    return out


def _neumaier(tot: float, comp: float, val: float) -> tuple[float, float]:
    nxt = tot + val
    return nxt, comp + (((tot - nxt) + val) if abs(tot) >= abs(val) else ((val - nxt) + tot))


def _pure_group_advantages_f64(vals: list[float], norm_kind: str, eps: float) -> list[float]:
    n = len(vals)
    if n <= 1 or all(v == vals[0] for v in vals):
        return [0.0] * n
    nf = float(n)
    st = 0.0
    sc = 0.0
    for x in vals:
        st, sc = _neumaier(st, sc, x)
    m0 = (st + sc) / nf
    if not math.isfinite(m0):
        return [0.0] * n
    rt = rc = m2t = m2c = 0.0
    for x in vals:
        d = x - m0
        rt, rc = _neumaier(rt, rc, d)
        m2t, m2c = _neumaier(m2t, m2c, d * d)
    delta = (rt + rc) / nf
    if not math.isfinite(delta):
        return [0.0] * n
    m2 = max((m2t + m2c) - nf * delta * delta, 0.0)
    if norm_kind in ("dr_grpo", "drgrpo"):
        sc_ = 1.0
    elif norm_kind == "rloo":
        sc_ = nf / (nf - 1.0)
    else:
        var = m2 / nf
        den = math.sqrt(var) + eps if math.isfinite(var) else 0.0
        sc_ = 0.0 if (den == 0.0 or not math.isfinite(den)) else (1.0 / den)
    return [0.0] * n if sc_ == 0.0 else [((x - m0) - delta) * sc_ for x in vals]


def _dispatch_adv(rewards: _SF, kind: str, eps: float, *, force_f64: bool) -> list[float]:
    norm = kind.strip().lower().replace("-", "_")
    code = _buffers.ADVANTAGE_KIND_CODES.get(norm)
    _chk(code is not None and math.isfinite(eps) and eps >= 0.0, f"invalid advantage args: {kind!r}", InvalidInputError)
    assert code is not None
    is_f32 = not force_f64 and (
        (isinstance(rewards, array.array) and rewards.typecode == _F32)
        or (isinstance(rewards, memoryview) and rewards.format == _F32)
    )
    vals = [float(r) for r in rewards]
    _chk(all(math.isfinite(v) for v in vals), "non-finite reward", InvalidInputError)
    adv = _pure_group_advantages_f64(vals, norm, eps)
    return [_clamp_f32(v) for v in adv] if is_f32 else adv


def compute_group_advantages_f64(rewards: _SF, kind: str = "grpo", eps: float = DEFAULT_GRPO_EPS) -> list[float]:
    return _dispatch_adv(rewards, kind, eps, force_f64=True)


def compute_group_advantages(rewards: _SF, kind: str = "grpo", eps: float = DEFAULT_GRPO_EPS) -> list[float]:
    return _dispatch_adv(rewards, kind, eps, force_f64=False)


def compute_grpo_advantages(rewards: _SF, eps: float = DEFAULT_GRPO_EPS) -> list[float]:
    return compute_group_advantages(rewards, "grpo", eps)


def _kl_step(tlp: float, rlp: float) -> tuple[float, float, float, float]:
    _chk(math.isfinite(tlp) and math.isfinite(rlp), "non-finite logprob", InvalidInputError)
    lr = tlp - rlp
    clr = max(-20.0, min(20.0, lr))
    if abs(clr) < 2e-2:
        p = ((((1.0 / 40320.0) * clr + 1.0 / 5040.0) * clr + 1.0 / 720.0) * clr + 1.0 / 120.0) * clr + 1.0 / 24.0
        k3 = max(0.0, clr * clr * ((p * clr + 1.0 / 6.0) * clr + 0.5))
        rho = 1.0 + clr + k3
    elif clr < -0.5:
        rho = math.exp(clr)
        k3 = max(0.0, (rho - 1.0) - clr)
    else:
        em1 = math.expm1(clr)
        rho = 1.0 + em1
        k3 = max(0.0, em1 - clr)
    return lr, clr, rho, k3


def _valid_th(lo: float, hi: float, req_lo: bool) -> bool:
    return not (lo < 0.0 or hi < 0.0 or not math.isfinite(hi) or (req_lo and (not math.isfinite(lo) or lo > hi)))


def _mk_corr_cls_methods() -> None:
    for nm, kw in (
        ("token_tis", "hi"),
        ("seq_tis", "hi"),
        ("gspo_seq", "lh"),
        ("ice_pop", "lh"),
        ("mis_token", "lh"),
        ("mis_seq", "lh"),
        ("cispo", "lh"),
    ):
        if kw == "hi":

            def _f1(cls: type[RolloutCorrConfigV4], thresh: float, _m: str = nm) -> RolloutCorrConfigV4:
                return cls(_m, is_thresh_hi=float(thresh))

            setattr(RolloutCorrConfigV4, nm, classmethod(_f1))
        else:

            def _f2(cls: type[RolloutCorrConfigV4], lo: float, hi: float, _m: str = nm) -> RolloutCorrConfigV4:
                return cls(_m, float(lo), float(hi))

            setattr(RolloutCorrConfigV4, nm, classmethod(_f2))
    RolloutCorrConfigV4.icepop = RolloutCorrConfigV4.ice_pop  # type: ignore[attr-defined]


class RolloutCorrConfigV4(
    namedtuple(
        "RolloutCorrConfigV4",
        (
            "is_mode",
            "is_thresh_lo",
            "is_thresh_hi",
            "rs_mode",
            "rs_thresh_lo",
            "rs_thresh_hi",
        ),
        defaults=("none", 0.0, math.inf, "none", 0.0, math.inf),
    )
):
    __slots__ = ()

    @classmethod
    def none(cls) -> RolloutCorrConfigV4:
        return cls()

    @classmethod
    def geo_rs(cls, lo: float, hi: float) -> RolloutCorrConfigV4:
        return cls(rs_mode="geo_rs", rs_thresh_lo=float(lo), rs_thresh_hi=float(hi))

    @classmethod
    def k3_rs(cls, max_k3: float) -> RolloutCorrConfigV4:
        return cls(rs_mode="k3_rs", rs_thresh_hi=float(max_k3))

    def with_rs(self, rs_mode: str, lo: float, hi: float) -> RolloutCorrConfigV4:
        return self._replace(rs_mode=rs_mode, rs_thresh_lo=float(lo), rs_thresh_hi=float(hi))


_mk_corr_cls_methods()


class RolloutCorrOutputV4(
    namedtuple(
        "RolloutCorrOutputV4",
        (
            "is_weights",
            "mod_mask",
            "gspo_seq_ratios",
            "active_tokens",
            "k1_kl",
            "k2_kl",
            "k3_kl",
            "ess",
            "chi2_token",
            "clip_frac_lo",
            "clip_frac_hi",
            "rs_masked_frac",
        ),
    )
):
    __slots__ = ()

    @property
    def modified_loss_mask(self) -> Any:
        return self.mod_mask

    @property
    def kl(self) -> float:
        return self.k1_kl


def _val_corr_args(
    n: int, tl: int, rl: int, cu: _SI, cfg: RolloutCorrConfigV4, *, mono: bool = True
) -> tuple[str, int, str, int]:
    im = cfg.is_mode.strip().lower().replace("-", "_")
    rm = cfg.rs_mode.strip().lower().replace("-", "_")
    ic = _buffers.IS_MODE_CODES.get(im)
    rc = _buffers.RS_MODE_CODES.get(rm)
    bad = (
        tl != n
        or rl != n
        or not cu
        or int(cu[0]) != 0
        or int(cu[-1]) != n
        or (mono and any(int(cu[i + 1]) < int(cu[i]) for i in range(len(cu) - 1)))
    )
    _chk(not bad and ic is not None and rc is not None, "invalid rollout correction v4 inputs", InvalidInputError)
    assert ic is not None and rc is not None
    _chk(
        not (
            (im in ("token_tis", "seq_tis") and not _valid_th(0.0, cfg.is_thresh_hi, False))
            or (
                im in ("gspo_seq", "ice_pop", "icepop", "mis_token", "mis_seq", "cispo")
                and not _valid_th(cfg.is_thresh_lo, cfg.is_thresh_hi, True)
            )
            or (rm == "geo_rs" and not _valid_th(cfg.rs_thresh_lo, cfg.rs_thresh_hi, True))
            or (rm == "k3_rs" and not _valid_th(0.0, cfg.rs_thresh_hi, False))
        ),
        "invalid rollout correction v4 thresholds",
        InvalidInputError,
    )
    return im, ic, rm, rc


def _pure_rollout_correction_v4(
    tlp: _SF, rlp: _SF, lm: _SI, cu: _SI, cfg: RolloutCorrConfigV4, im: str, rm: str, *, cast_f32: bool = True
) -> RolloutCorrOutputV4:
    n = len(lm)
    is_w = [0.0] * n
    mod_m = [0] * n
    gspo_r = []
    active = 0
    kept = 0
    clo = 0
    chi = 0
    gt = [0.0] * 6
    gc_ = [0.0] * 6
    for s in range(len(cu) - 1):
        st = [0.0] * 4
        sc = [0.0] * 4
        cached = []
        for t in range(int(cu[s]), int(cu[s + 1])):
            if not lm[t]:
                continue
            tl = float(tlp[t])
            rl = float(rlp[t])
            _chk(math.isfinite(tl) and math.isfinite(rl), "non-finite logprob", InvalidInputError)
            lr, _, rho, k3 = _kl_step(_clamp_f32(tl) if cast_f32 else tl, _clamp_f32(rl) if cast_f32 else rl)
            for j, v in enumerate((lr, 0.5 * lr * lr, k3, (rho - 1.0) ** 2)):
                st[j], sc[j] = _neumaier(st[j], sc[j], v)
            cached.append((t, rho))
        sa = len(cached)
        if not sa:
            gspo_r.append(1.0)
            continue
        ss = [st[j] + sc[j] for j in range(4)]
        active += sa
        for j, v in enumerate((-ss[0], ss[1], ss[2], ss[3])):
            gt[j], gc_[j] = _neumaier(gt[j], gc_[j], v)
        gs_s = math.exp(max(-20.0, min(20.0, ss[0] / sa)))
        gspo_r.append(gs_s)
        if (rm == "geo_rs" and not (cfg.rs_thresh_lo <= gs_s <= cfg.rs_thresh_hi)) or (
            rm == "k3_rs" and (ss[2] / sa) > cfg.rs_thresh_hi
        ):
            continue
        srho = math.exp(max(-20.0, min(20.0, ss[0])))
        lo = cfg.is_thresh_lo
        hi = cfg.is_thresh_hi
        for t, rho in cached:
            if im == "none":
                wv: float | None = 1.0
            elif im in ("token_tis", "seq_tis"):
                r = rho if im == "token_tis" else srho
                chi = chi + int(r > hi)
                wv = min(r, hi)
            elif im in ("gspo_seq", "cispo"):
                r = gs_s if im == "gspo_seq" else rho
                clo = clo + int(r < lo)
                chi = chi + int(r > hi)
                wv = max(lo, min(hi, r))
            else:
                r = srho if im == "mis_seq" else rho
                clo = clo + int(r < lo)
                chi = chi + int(r > hi)
                wv = r if lo <= r <= hi else None
            if wv is not None:
                mod_m[t] = 1
                kept = kept + 1
                is_w[t] = _clamp_f32(wv)
                gt[4], gc_[4] = _neumaier(gt[4], gc_[4], wv)
                gt[5], gc_[5] = _neumaier(gt[5], gc_[5], wv * wv)
    if active == 0:
        return RolloutCorrOutputV4(is_w, mod_m, gspo_r, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    af = float(active)
    gs = [gt[j] + gc_[j] for j in range(6)]
    return RolloutCorrOutputV4(
        is_w,
        mod_m,
        gspo_r,
        active,
        gs[0] / af,
        gs[1] / af,
        gs[2] / af,
        (gs[4] * gs[4]) / (af * gs[5]) if gs[5] > 0.0 else 0.0,
        gs[3] / af,
        clo / af,
        chi / af,
        (active - kept) / af,
    )


def compute_rollout_correction_v4(
    train_logprobs: _SF,
    rollout_logprobs: _SF,
    loss_mask: _SI,
    cu_seqlens: _SI,
    config: RolloutCorrConfigV4 | None = None,
    *,
    is_mode: str = "none",
    is_thresh_lo: float = 0.0,
    is_thresh_hi: float = math.inf,
    rs_mode: str = "none",
    rs_thresh_lo: float = 0.0,
    rs_thresh_hi: float = math.inf,
    as_lists: bool = True,
    out_is_weights: Any = None,
    out_mod_mask: Any = None,
    out_gspo_ratios: Any = None,
) -> RolloutCorrOutputV4:
    cfg = (
        config
        if config is not None
        else RolloutCorrConfigV4(is_mode, is_thresh_lo, is_thresh_hi, rs_mode, rs_thresh_lo, rs_thresh_hi)
    )
    im, ic, rm, rc = _val_corr_args(
        len(loss_mask), len(train_logprobs), len(rollout_logprobs), cu_seqlens, cfg, mono=True
    )
    res = _pure_rollout_correction_v4(train_logprobs, rollout_logprobs, loss_mask, cu_seqlens, cfg, im, rm)
    return (
        res
        if as_lists
        else res._replace(
            is_weights=array.array(_F32, res.is_weights),
            mod_mask=bytearray(res.mod_mask),
            gspo_seq_ratios=array.array(_F64, res.gspo_seq_ratios),
        )
    )


def compute_rollout_correction_v4_zero_copy(
    train_logprobs: _SF,
    rollout_logprobs: _SF,
    loss_mask: _SI,
    cu_seqlens: _SI,
    config: RolloutCorrConfigV4 | None = None,
    **kw: Any,
) -> RolloutCorrOutputV4:
    return compute_rollout_correction_v4(
        train_logprobs, rollout_logprobs, loss_mask, cu_seqlens, config, as_lists=False, **kw
    )


def compute_rollout_correction(
    train_logprobs: _SF,
    rollout_logprobs: _SF,
    loss_mask: _SI,
    cu_seqlens: _SI,
    *,
    is_mode: str = "none",
    is_thresh_lo: float = 0.0,
    is_thresh_hi: float = math.inf,
    rs_mode: str = "none",
    rs_thresh_lo: float = 0.0,
    rs_thresh_hi: float = math.inf,
) -> dict[str, Any]:
    im = is_mode.lower()
    rm = rs_mode.lower()
    _chk(
        im in ("none", "token_tis", "seq_tis", "icepop") and rm in ("none", "geo_rs", "k3_rs"),
        "invalid rollout correction args",
        InvalidInputError,
    )
    cfg = RolloutCorrConfigV4(im, is_thresh_lo, is_thresh_hi, rm, rs_thresh_lo, rs_thresh_hi)
    _val_corr_args(len(loss_mask), len(train_logprobs), len(rollout_logprobs), cu_seqlens, cfg)
    out = _pure_rollout_correction_v4(
        train_logprobs, rollout_logprobs, loss_mask, cu_seqlens, cfg, im, rm, cast_f32=False
    )
    return {
        "is_weights": out.is_weights,
        "modified_loss_mask": out.mod_mask,
        "kl": out.k1_kl,
        "k3_kl": out.k3_kl,
        "chi2_token": out.chi2_token,
        "ess": out.ess,
        "rs_masked_frac": out.rs_masked_frac,
    }


def _tim_sums_py(rlp: Any, lm: Any, hlp: Any, tlp: _SF) -> tuple[int, int, float, float, float, float, float]:
    active = 0
    exact = 0
    mdiff = 0.0
    sdiff = 0.0
    kls = 0.0
    k3s = 0.0
    mis = 1.0
    for t in range(len(lm)):
        if lm[t] and hlp[t]:
            tl = float(tlp[t])
            rl = float(rlp[t])
            lr, _, rho, k3 = _kl_step(tl, rl)
            d = abs(tl - rl)
            active = active + 1
            sdiff = sdiff + d
            mdiff = max(mdiff, d)
            exact = exact + int(_PACK_F32(tl) == _PACK_F32(rl))
            mis = max(mis, rho)
            kls = kls - lr
            k3s = k3s + k3
    return active, exact, mdiff, sdiff, kls, k3s, mis


def _verify_tim(
    rlp: Any, lm: Any, hlp: Any, tlp: _SF, *, max_kl: float = 0.01, max_abs_diff: float = 1e-2, strict: bool = True
) -> dict[str, Any]:
    n = len(lm)
    _chk(len(tlp) == n, f"trainer_logprobs len {len(tlp)} != {n}", InvalidInputError)
    active, exact, mdiff, sdiff, kls, k3s, mis = _tim_sums_py(rlp, lm, hlp, tlp)
    res: dict[str, Any] = {
        "active_tokens": active,
        "bit_exact_frac": exact / active if active else 1.0,
        "max_abs_diff": mdiff,
        "mean_abs_diff": sdiff / active if active else 0.0,
        "kl": kls / active if active else 0.0,
        "k3_kl": k3s / active if active else 0.0,
        "max_is_ratio": mis,
    }
    res["passed"] = res["k3_kl"] <= max_kl and abs(res["kl"]) <= max_kl and mdiff <= max_abs_diff
    if strict and not res["passed"]:
        raise IntegrityError(
            f"TIM breached: k3_kl={res['k3_kl']:.6g}, max_abs_diff={mdiff:.6g}", code="INTEGRITY_VIOLATION", details=res
        )
    return res


class BlockSparseTreeMask(
    namedtuple(
        "BlockSparseTreeMask",
        (
            "num_q_blocks",
            "block_size",
            "kv_num_blocks",
            "kv_indices",
            "full_kv_num_blocks",
            "full_kv_indices",
            "empty_blocks",
            "full_blocks",
            "partial_blocks",
        ),
    )
):
    __slots__ = ()

    @property
    def sparsity_ratio(self) -> float:
        tot = self.num_q_blocks * self.num_q_blocks
        return 0.0 if tot == 0 else self.empty_blocks / float(tot)


def build_block_sparse_mask(euler_tout: _SI, block_size: int = 128) -> BlockSparseTreeMask:
    n = len(euler_tout)
    _chk(
        0 <= block_size <= 0xFFFF and not (n > 0 and block_size == 0),
        f"invalid block_size: {block_size}",
        InvalidInputError,
    )
    if n == 0:
        e = ZeroCopyBuffer(array.array(_U32_CODE), "u32")
        return BlockSparseTreeMask(0, int(block_size), e, e, e, e, 0, 0, 0)
    bs = int(block_size)
    m = (n + int(block_size) - 1) // int(block_size)
    spans = [[int(euler_tout[k]) for k in range(i * bs, min((i + 1) * bs, n))] for i in range(m)]
    kn_a, ki_a, fn_a, fi_a = (array.array(_U32_CODE) for _ in range(4))
    for i in range(m):
        q_lo = i * bs
        q_hi = min((i + 1) * bs, n) - 1
        p0 = len(ki_a)
        f0 = len(fi_a)
        for j in range(i):
            if max(spans[j]) >= q_lo:
                (fi_a if min(spans[j]) >= q_hi else ki_a).append(j)
        (fi_a if q_lo == q_hi else ki_a).append(i)
        kn_a.append(len(ki_a) - p0)
        fn_a.append(len(fi_a) - f0)
    fb = len(fi_a)
    pb = len(ki_a)
    return BlockSparseTreeMask(
        m, bs, *(ZeroCopyBuffer(x, "u32") for x in (kn_a, ki_a, fn_a, fi_a)), m * m - fb - pb, fb, pb
    )


def compute_model_kv_sig(
    model_id: str,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    kv_dtype: int = 0,
    rope_theta: float = 10_000.0,
    rope_cfg: str = "",
) -> bytes:
    _chk(
        0 <= num_layers <= _U32_MAX
        and 0 <= num_kv_heads <= _U32_MAX
        and 0 <= head_dim <= _U32_MAX
        and 0 <= kv_dtype <= 0xFF,
        "model KV signature integer field out of range",
        InvalidInputError,
    )
    mb = model_id.encode("utf-8")
    rb = rope_cfg.encode("utf-8")
    return blake3_256_parts(
        (
            b"maxq:kv_model_sig:v1",
            struct.pack("<Q", len(mb)),
            mb,
            struct.pack(
                "<IIIBdQ",
                num_layers,
                num_kv_heads,
                head_dim,
                kv_dtype,
                0.0 if rope_theta == 0.0 else float(rope_theta),
                len(rb),
            ),
            rb,
        )
    )


def kv_prefix_hashes(
    tokens: _SI, tok_hash: _Buf | str | TokenizerSpec, model_kv_sig: _Buf | str, block_size: int = 16
) -> list[bytes]:
    _chk(0 < block_size <= _U32_MAX, f"block_size must be in 1..2^32-1, got {block_size}", InvalidInputError)
    th_b = tok_hash.tokenizer_hash if isinstance(tok_hash, TokenizerSpec) else normalize_content_hash(tok_hash)
    sig_b = normalize_content_hash(model_kv_sig)
    arr = (
        tokens
        if isinstance(tokens, array.array) and tokens.typecode == _U32_CODE
        else array.array(_U32_CODE, (int(t) for t in tokens))
    )
    nb = len(arr) // block_size
    if nb == 0:
        return []
    if not _LE:
        arr = array.array(_U32_CODE, arr)
        arr.byteswap()
    mv = memoryview(arr).cast("B")
    bsb = struct.pack("<I", block_size)
    stride = block_size * 4
    prev = ZERO_HASH
    out = []
    for i in range(nb):
        prev = blake3_256_parts(
            (b"maxq:kv_blk:v1", prev, th_b, sig_b, bsb, struct.pack("<Q", i), mv[i * stride : (i + 1) * stride])
        )
        out.append(prev)
    return out


def _coerce_col(val: Any, dt: str) -> memoryview | array.array[Any]:
    _, _, esz, _, tc, _, _, conv = _DTYPE_META[dt]
    if isinstance(val, memoryview):
        if val.format == tc and val.ndim == 1:
            return val
        if tc != "B" and val.format == "B" and _LE and len(val) % esz == 0:
            return val.cast(tc)
        return array.array(tc, (conv(x) for x in val))
    if tc == "B" and isinstance(val, (bytes, bytearray)):
        return memoryview(val)
    if isinstance(val, array.array) and val.typecode == tc:
        return val
    return array.array(tc, (conv(x) for x in val))


def _col_le(col: Any, dt: str) -> memoryview | bytes:
    if dt == "u8" or _LE:
        return memoryview(col).cast("B")
    return struct.pack(f"<{len(col)}{_DTYPE_META[dt][6]}", *col)


def _view_le(sec: memoryview, dt: str, cnt: int) -> memoryview | array.array[Any]:
    if dt == "u8":
        return sec
    tc = _DTYPE_META[dt][4]
    sfmt = _DTYPE_META[dt][6]
    return sec.cast(tc) if _LE else array.array(tc, struct.unpack(f"<{cnt}{sfmt}", sec))


def _to_array(col: Any, dt: str) -> array.array[Any]:
    tc = _DTYPE_META[dt][4]
    if isinstance(col, array.array) and col.typecode == tc:
        return col
    arr: array.array[Any] = array.array(tc)
    arr.frombytes(memoryview(col).cast("B"))
    return arr


def _exceeds(col: Any, lim: int, na: Any | None = None) -> bool:
    if na is not None and hasattr(na, "size") and hasattr(na, "max"):
        return False if int(na.size) == 0 else int(na.max()) > lim
    return any(int(v) > lim for v in col)


class _BatchMixin:
    _SPEC: tuple[tuple[str, ...], ...]
    _EQ_SCALARS: tuple[str, ...]
    _LP: str

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return all(getattr(self, k) == getattr(other, k) for k in self._EQ_SCALARS) and all(
            getattr(self, s[0]).tolist() == getattr(other, s[0]).tolist() for s in self._SPEC
        )

    def column(self, name: str, *, signed: bool = False) -> ZeroCopyBuffer:
        spec = next((s for s in self._SPEC if s[0] == name), None)
        _chk(spec is not None, f"unknown column: {name!r}", InvalidInputError)
        assert spec is not None
        dt = "i32" if (signed and spec[1] == "u32") else spec[1]
        return ZeroCopyBuffer(_col_le(getattr(self, name), spec[1]), dt)

    def to_views(self) -> dict[str, ZeroCopyBuffer]:
        return {s[0]: self.column(s[0]) for s in self._SPEC}

    def to_memoryviews(self) -> dict[str, memoryview]:
        return {s[0]: memoryview(getattr(self, s[0])) for s in self._SPEC}

    def to_arrays(self) -> dict[str, array.array[Any]]:
        return {s[0]: _to_array(getattr(self, s[0]), s[1]) for s in self._SPEC}

    def to_numpy(self) -> dict[str, Any]:
        try:
            import numpy as np  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("numpy required") from exc
        rb = getattr(self, "_raw_buffer", None)
        hdr = getattr(self, "_header", None)
        if rb is not None and hdr is not None:
            cnts = {"tt": hdr.total_tokens, "bs": hdr.batch_size, "bs1": hdr.batch_size + 1}
            return {
                s[0]: np.frombuffer(
                    rb, dtype=np.dtype(_DTYPE_META[s[1]][5]), count=cnts[s[2]], offset=getattr(hdr, f"{s[0]}_offset")
                )
                for s in self._SPEC
            }
        out = {
            s[0]: np.frombuffer(_col_le(getattr(self, s[0]), s[1]), dtype=np.dtype(_DTYPE_META[s[1]][5]))
            for s in self._SPEC
        }
        r3s = getattr(self, "r3_slots_per_token", 0)
        if r3s:
            out["r3_experts"] = np.frombuffer(getattr(self, "r3_experts"), dtype=np.uint16).reshape(
                len(getattr(self, "input_ids")), r3s
            )
        return out

    def _torch_dt(self, name: str, dt: str, col: Any, ids_dt: str, na: Any = None) -> str:
        if name == "input_ids":
            _chk(not (ids_dt == "int32" and _exceeds(col, _I32_MAX, na)), "input_ids >= 2^31", InvalidInputError)
            return ids_dt
        if name == "leaf_node_indices":
            return "int64" if any(v != _U32_MAX and v > _I32_MAX for v in col) else "int32"
        if name == "policy_versions":
            _chk(not _exceeds(col, _I64_MAX, na), "policy_versions >= 2^63", InvalidInputError)
            return "int64"
        return (
            ("int64" if _exceeds(col, _I32_MAX, na) else "int32")
            if dt == "u32"
            else {"i32": "int32", "u8": "uint8", "f32": "float32", "u64": "int64"}[dt]
        )

    def to_torch(self, device: Any = None, *, ids_dtype: str = "int64") -> dict[str, Any]:
        _chk(ids_dtype in ("int32", "int64"), f"unsupported ids_dtype: {ids_dtype!r}", InvalidInputError)
        try:
            import torch  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError("PyTorch required") from exc
        try:
            import numpy as np  # type: ignore[import-not-found]

            nb = self.to_numpy()
            for nm, dl, *_ in self._SPEC:
                if nm in nb and dl in ("u32", "u64"):
                    dnm = self._torch_dt(nm, dl, getattr(self, nm), ids_dtype, nb[nm])
                    nb[nm] = (
                        nb[nm].view(getattr(np, dnm))
                        if (dnm == "int32" or dl == "u64")
                        else nb[nm].astype(np.int64, copy=False)
                    )
            if "r3_experts" in nb:
                nb["r3_experts"] = nb["r3_experts"].astype(np.int32)
            res = {k: torch.from_numpy(a if a.flags.writeable else a.copy()) for k, a in nb.items()}
        except ImportError:
            res = {}
            for nm, dl, *_ in self._SPEC:
                col = getattr(self, nm)
                dnm = self._torch_dt(nm, dl, col, ids_dtype)
                vals = col.tolist()
                if nm == "leaf_node_indices" and dnm == "int32":
                    vals = [-1 if v == _U32_MAX else v for v in vals]
                res[nm] = torch.tensor(vals, dtype=getattr(torch, dnm))
            r3s = getattr(self, "r3_slots_per_token", 0)
            if r3s:
                res["r3_experts"] = torch.tensor(list(getattr(self, "r3_experts")), dtype=torch.int32).reshape(
                    len(getattr(self, "input_ids")), r3s
                )
        return {k: (t.to(device) if device is not None else t) for k, t in res.items()}

    def verify_tim(
        self, trainer_logprobs: _SF, *, max_kl: float = 0.01, max_abs_diff: float = 1e-2, strict: bool = True
    ) -> dict[str, Any]:
        return _verify_tim(
            getattr(self, self._LP),
            getattr(self, "loss_mask"),
            getattr(self, "has_logprobs"),
            trainer_logprobs,
            max_kl=max_kl,
            max_abs_diff=max_abs_diff,
            strict=strict,
        )


class _TreeOpsMixin:
    @property
    def dedup_ratio(self) -> float:
        n = len(self.input_ids)  # type: ignore[attr-defined]
        return 1.0 if not n else self.flat_tokens / float(n)  # type: ignore[attr-defined]

    def is_ancestor(self, a: int, u: int) -> bool:
        tin = self.euler_tin  # type: ignore[attr-defined]
        tout = self.euler_tout  # type: ignore[attr-defined]
        return bool(tin[a] <= tin[u] <= tout[a])

    def unpack_r3_experts(self) -> array.array[int]:
        slots = self.r3_slots_per_token  # type: ignore[attr-defined]
        p = self.r3_experts_packed  # type: ignore[attr-defined]
        if not slots or p is None:
            return array.array("H")
        return _bitunpack_u16(
            p.memoryview if isinstance(p, ZeroCopyBuffer) else p, self.r3_bit_width, len(self.input_ids) * slots
        )  # type: ignore[attr-defined]

    def unpack_rollout(self, index: int) -> list[int]:
        leaves = self.leaf_node_indices  # type: ignore[attr-defined]
        iids = self.input_ids  # type: ignore[attr-defined]
        if not (0 <= index < len(leaves)):
            return []
        cur = int(leaves[index])
        if cur == _U32_MAX or cur >= len(iids):
            return []
        par = self.parent_idx  # type: ignore[attr-defined]
        toks = []
        while cur >= 0:
            toks.append(int(iids[cur]))
            cur = int(par[cur])
        toks.reverse()
        return toks


def _as_mv(f: Any) -> memoryview:
    return memoryview(f.mv if hasattr(f, "mv") and isinstance(f.mv, memoryview) else f).cast("B")


def _ver_b3(mv: memoryview, end: int, label: str, *, code: str | None = None) -> None:
    if blake3_256(mv[:end]) != bytes(mv[end:]):
        raise IntegrityError(f"{label} BLAKE3 mismatch", code=code)


def _pack_rids(rids: Sequence[str]) -> bytes:
    return b"".join(parse_run_id_u128(r).to_bytes(16, "little") for r in rids)


_U128_MAX = 1 << 128
_HEX32 = "%032x".__mod__
_UUID_HEX_RE = re.compile(r"(.{8})(.{4})(.{4})(.{4})(.{12})")


def _dec_rids(sec: memoryview, cnt: int) -> list[str]:
    if cnt == 0:
        return []
    out = _UUID_HEX_RE.sub(r"\1-\2-\3-\4-\5 ", sec.tobytes()[::-1].hex()).split()
    out.reverse()
    return out


def _format_run_ids(run_ids: Sequence[Any]) -> list[str]:
    if (
        isinstance(run_ids, (list, tuple))
        and run_ids
        and type(run_ids[0]) is int
        and all(type(r) is int and 0 <= r < _U128_MAX for r in run_ids)
    ):
        return [f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}" for h in map(_HEX32, run_ids)]
    return [format_run_id(r) for r in run_ids]


def _dec_tok(raw: memoryview, label: str) -> TokenizerSpec:
    try:
        return TokenizerSpec.from_wire_dict(json.loads(bytes(raw).decode("utf-8")))
    except Exception as exc:
        raise CorruptionError(f"{label} meta decode failed: {exc}") from exc


def _exp_r3(has_r3: bool, nn: int, slots: int, bits: int, label: str) -> int:
    _chk((slots != 0 and bits <= 32) if has_r3 else not (slots or bits), f"corrupt {label} R3 header")
    return ((nn * slots * bits + 7) // 8) if (has_r3 and nn * slots and bits) else 0


class PrefixGroup(
    namedtuple("PrefixGroup", ("group_id", "shared_prefix_len", "member_indices", "prefix_hash"), defaults=(ZERO_HASH,))
):
    __slots__ = ()

    def __new__(
        cls, group_id: int, shared_prefix_len: int, member_indices: Sequence[int], prefix_hash: Any = ZERO_HASH
    ) -> PrefixGroup:
        return super().__new__(
            cls,
            int(group_id),
            int(shared_prefix_len),
            [int(i) for i in member_indices],
            normalize_content_hash(prefix_hash),
        )

    @property
    def prefix_hash_hex(self) -> str:
        return self.prefix_hash.hex()

    def to_wire_dict(self) -> dict[str, Any]:
        return {
            "group_id": self.group_id,
            "shared_prefix_len": self.shared_prefix_len,
            "member_indices": list(self.member_indices),
            "prefix_hash": list(self.prefix_hash),
        }

    @classmethod
    def from_wire_dict(cls, d: Mapping[str, Any]) -> PrefixGroup:
        return cls(d["group_id"], d["shared_prefix_len"], d["member_indices"], d.get("prefix_hash", ZERO_HASH))


MqtrHeader = namedtuple(
    "MqtrHeader",
    (
        "version",
        "flags",
        "batch_size",
        "total_tokens",
        "shared_prefix_tokens",
        "prefix_group_count",
        "meta_offset",
        "meta_len",
        "run_ids_offset",
        "input_ids_offset",
        "cu_seqlens_offset",
        "loss_mask_offset",
        "logprobs_offset",
        "has_logprobs_offset",
        "rewards_offset",
        "advantages_offset",
        "total_len",
    ),
)


class TrainingBatch(_BatchMixin):
    """Packed FlashAttention-style RL/SFT training batch (MQTR v1)."""

    _SPEC = _COLS1
    _LP = "logprobs"
    _EQ_SCALARS = ("tokenizer", "batch_size", "run_ids", "shared_prefix_tokens", "prefix_tree_groups")

    def __init__(
        self,
        tokenizer: TokenizerSpec,
        batch_size: int,
        run_ids: Sequence[Any],
        input_ids: Any,
        cu_seqlens: Any,
        loss_mask: Any,
        logprobs: Any,
        has_logprobs: Any,
        rewards: Any,
        advantages: Any,
        shared_prefix_tokens: int = 0,
        prefix_tree_groups: Sequence[Any] = (),
        _raw_buffer: Any = None,
        _header: MqtrHeader | None = None,
        _formatted_run_ids: bool = False,
    ) -> None:
        self.tokenizer = tokenizer
        self.batch_size = int(batch_size)
        if _formatted_run_ids and type(run_ids) is list:
            self.run_ids = run_ids
        else:
            self.run_ids = _format_run_ids(run_ids)
        vals = (input_ids, cu_seqlens, loss_mask, logprobs, has_logprobs, rewards, advantages)
        for (n, dt, _), v in zip(_COLS1, vals):
            setattr(self, n, _coerce_col(v, dt))
        self.shared_prefix_tokens = int(shared_prefix_tokens)
        self._raw_buffer = _raw_buffer
        self._header = _header
        self.prefix_tree_groups = [
            g if isinstance(g, PrefixGroup) else PrefixGroup.from_wire_dict(g) for g in prefix_tree_groups
        ]

    @property
    def header(self) -> MqtrHeader | None:
        return self._header

    @property
    def total_tokens(self) -> int:
        return len(self.input_ids)

    @property
    def run_id_u128s(self) -> list[int]:
        return [parse_run_id_u128(r) for r in self.run_ids]

    def validate(self) -> None:
        bs = self.batch_size
        tt = len(self.input_ids)
        cnts = {"tt": tt, "bs": bs, "bs1": bs + 1}
        _chk(
            0 <= bs <= _U32_MAX
            and tt <= _U32_MAX
            and len(self.run_ids) == bs
            and all(len(getattr(self, n)) == cnts[ck] for n, _, ck in _COLS1),
            "invalid TrainingBatch dimensions",
        )
        _chk(
            self.cu_seqlens[0] == 0
            and self.cu_seqlens[bs] == tt
            and all(self.cu_seqlens[i + 1] >= self.cu_seqlens[i] for i in range(bs)),
            "invalid cu_seqlens",
        )
        _chk(all(0 <= i < bs for g in self.prefix_tree_groups for i in g.member_indices), "prefix group out of range")

    def max_seqlen(self) -> int:
        return max((int(self.cu_seqlens[i + 1]) - int(self.cu_seqlens[i]) for i in range(self.batch_size)), default=0)

    def _sl(self, col: Any, i: int) -> Any:
        return None if not (0 <= i < self.batch_size) else col[self.cu_seqlens[i] : self.cu_seqlens[i + 1]]

    def seq_tokens(self, i: int) -> Any:
        return self._sl(self.input_ids, i)

    def seq_loss_mask(self, i: int) -> Any:
        return self._sl(self.loss_mask, i)

    def seq_logprobs(self, i: int) -> Any:
        return self._sl(self.logprobs, i)

    def trainable_token_count(self) -> int:
        return sum(1 for m in self.loss_mask if m != 0)

    def kv_prefill_tokens_saved(self) -> int:
        return sum(
            (len(g.member_indices) - 1) * g.shared_prefix_len
            for g in self.prefix_tree_groups
            if len(g.member_indices) >= 2
        )

    def prefix_dedup_ratio(self) -> float:
        return 0.0 if not len(self.input_ids) else self.kv_prefill_tokens_saved() / float(len(self.input_ids))

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> TrainingBatch:
        b = cls(
            TokenizerSpec.from_wire_dict(d["tokenizer"]),
            int(d["batch_size"]),
            [format_run_id(r) for r in d["run_ids"]],
            **{n: d[n] for n, _, _ in _COLS1},
            shared_prefix_tokens=int(d.get("shared_prefix_tokens", 0)),
            prefix_tree_groups=[PrefixGroup.from_wire_dict(g) for g in d.get("prefix_tree_groups", ())],
        )
        b.validate()
        return b

    def encode_mqtr(self) -> bytes:
        return encode_mqtr(self)

    @classmethod
    def from_mqtr(cls, data: _Buf) -> TrainingBatch:
        return decode_mqtr(data)


def encode_mqtr(batch: TrainingBatch) -> bytes:
    batch.validate()
    bs, tt, pgc = batch.batch_size, len(batch.input_ids), len(batch.prefix_tree_groups)
    _chk(pgc <= _U32_MAX and 0 <= batch.shared_prefix_tokens <= _U32_MAX, "u32 overflow", InvalidInputError)
    mb = json.dumps(
        {
            "tokenizer": batch.tokenizer.to_wire_dict(),
            "prefix_tree_groups": [g.to_wire_dict() for g in batch.prefix_tree_groups],
        },
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    secs: list[bytes | memoryview] = [
        mb,
        _pack_rids(batch.run_ids),
        *(_col_le(getattr(batch, n), dt) for n, dt, _ in _COLS1),
    ]
    offs, cur = [], MQTR_HEADER_LEN
    for s in secs:
        offs.append(cur)
        cur = (cur + len(s) + 7) & ~7
    buf = bytearray(
        _HDR_V1_STRUCT.pack(
            MQTR_MAGIC,
            MQTR_VERSION,
            0,
            bs,
            tt,
            batch.shared_prefix_tokens,
            pgc,
            offs[0],
            len(mb),
            *offs[1:],
            cur + MQTR_CHECKSUM_LEN,
            b"\x00" * 16,
        )
    )
    for s in secs:
        buf.extend(s)
        buf.extend(b"\x00" * (-len(buf) % 8))
    buf.extend(blake3_256(buf))
    return bytes(buf)


def parse_mqtr_header(data: Any, *, verify_checksum: bool | None = None) -> MqtrHeader:
    mv = _as_mv(data)
    _chk(len(mv) >= MQTR_HEADER_LEN + MQTR_CHECKSUM_LEN, "invalid MQTR v1 header: buffer too short")
    u = _HDR_V1_STRUCT.unpack_from(mv, 0)
    _chk(u[0] == MQTR_MAGIC and u[1] == MQTR_VERSION, "invalid MQTR v1 magic or version")
    hdr = MqtrHeader(*u[1:-1])
    _chk(hdr.total_len == len(mv), f"MQTR v1 length mismatch: {hdr.total_len} != {len(mv)}")
    if True if verify_checksum is None else bool(verify_checksum):
        _ver_b3(mv, len(mv) - MQTR_CHECKSUM_LEN, "MQTR")
    return hdr


def decode_mqtr(data: Any, *, verify_checksum: bool | None = None) -> TrainingBatch:
    mv = _as_mv(data)
    hdr = parse_mqtr_header(mv, verify_checksum=verify_checksum)
    end = len(mv) - MQTR_CHECKSUM_LEN
    bs = hdr.batch_size

    def sl(off: int, ln: int) -> memoryview:
        _chk(off % 8 == 0 and off >= MQTR_HEADER_LEN and ln >= 0 and off + ln <= end, "MQTR section bounds invalid")
        return mv[off : off + ln]

    cnts = {"tt": hdr.total_tokens, "bs": bs, "bs1": bs + 1}
    msec = sl(hdr.meta_offset, hdr.meta_len)
    rsec = sl(hdr.run_ids_offset, bs * 16)
    cols = {
        n: _view_le(sl(getattr(hdr, f"{n}_offset"), cnts[ck] * _DTYPE_META[dt][2]), dt, cnts[ck])
        for n, dt, ck in _COLS1
    }
    try:
        meta = json.loads(bytes(msec).decode("utf-8"))
        tok = TokenizerSpec.from_wire_dict(meta["tokenizer"])
        pgs = [PrefixGroup.from_wire_dict(g) for g in meta["prefix_tree_groups"]]
    except Exception as exc:
        raise CorruptionError(f"MQTR meta decode failed: {exc}") from exc
    _chk(len(pgs) == hdr.prefix_group_count, "prefix_group_count mismatch")
    b = TrainingBatch(
        tok,
        bs,
        _dec_rids(rsec, bs),
        **cols,
        shared_prefix_tokens=hdr.shared_prefix_tokens,
        prefix_tree_groups=pgs,
        _raw_buffer=mv,
        _header=hdr,
    )
    b.validate()
    return b


class TreePackedBatch(_TreeOpsMixin, _BatchMixin):
    """Prefix-tree deduplicated RL rollout batch (MQTR v2) with Euler tour & R3 MoE routing."""

    _SPEC = _V2_ALL_COLS
    _LP = "rollout_logprobs"
    _EQ_SCALARS = (
        "tokenizer",
        "run_ids",
        "r3_experts_packed",
        "r3_bit_width",
        "r3_slots_per_token",
        "isoexec_digest",
        "flat_tokens",
        "prefixflow_prefix_nodes",
    )

    def __init__(
        self,
        tokenizer: TokenizerSpec,
        run_ids: Sequence[Any],
        policy_versions: Any,
        input_ids: Any,
        position_ids: Any,
        parent_idx: Any,
        euler_tin: Any,
        euler_tout: Any,
        branch_weights: Any,
        leaf_node_indices: Any,
        group_ids: Any,
        rewards: Any,
        advantages: Any,
        loss_mask: Any,
        rollout_logprobs: Any,
        has_logprobs: Any,
        r3_experts_packed: bytes = b"",
        r3_bit_width: int = 0,
        r3_slots_per_token: int = 0,
        isoexec_digest: bytes | None = None,
        flat_tokens: int = 0,
        prefixflow_prefix_nodes: int = 0,
        _raw_buffer: Any = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.run_ids = _format_run_ids(run_ids)
        cols = (
            input_ids,
            position_ids,
            euler_tin,
            euler_tout,
            parent_idx,
            branch_weights,
            leaf_node_indices,
            group_ids,
            rewards,
            advantages,
            loss_mask,
            has_logprobs,
            rollout_logprobs,
            policy_versions,
        )
        for (n, dt), v in zip(_V2_ALL_COLS, cols):
            setattr(self, n, _coerce_col(v, dt))
        self.r3_experts_packed = bytes(r3_experts_packed)
        self.r3_bit_width = r3_bit_width
        self.r3_slots_per_token = r3_slots_per_token
        self.isoexec_digest = normalize_content_hash(isoexec_digest) if isoexec_digest is not None else None
        self.flat_tokens = flat_tokens
        self.prefixflow_prefix_nodes = prefixflow_prefix_nodes
        self._raw_buffer = _raw_buffer

    @property
    def r3_experts(self) -> array.array[int]:
        return self.unpack_r3_experts()

    def flex_mask_mod(self, device: Any = None) -> Callable[[Any, Any, Any, Any], Any]:
        tin = self.euler_tin
        tout = self.euler_tout
        try:
            import torch  # type: ignore[import-not-found]

            tin = torch.as_tensor(list(tin), dtype=torch.int32, device=device)
            tout = torch.as_tensor(list(tout), dtype=torch.int32, device=device)
        except ImportError:
            pass

        def mask_mod(b: Any, h: Any, q: Any, kv: Any) -> Any:
            del b, h
            return (tin[kv] <= tin[q]) & (tin[q] <= tout[kv])

        return mask_mod

    def _sel_backend(self, dev: Any, ids_dt: str) -> dict[str, Any]:
        for fn in (lambda: self.to_torch(device=dev, ids_dtype=ids_dt), self.to_numpy):
            try:
                return fn()
            except ImportError:
                pass
        return {n: getattr(self, n).tolist() for n, _ in _V2_ALL_COLS}

    def _fw_dict(self, dev: Any, ids_dt: str, ren: Mapping[str, str], extra: Mapping[str, Any]) -> dict[str, Any]:
        return {
            **{ren.get(k, k): v for k, v in self._sel_backend(dev, ids_dt).items()},
            "run_ids": list(self.run_ids),
            "flex_mask_mod": self.flex_mask_mod(device=dev),
            "dedup_ratio": self.dedup_ratio,
            **extra,
        }

    def to_verl(self, device: Any = None, *, ids_dtype: str = "int64") -> dict[str, Any]:
        t = self._sel_backend(device, ids_dtype)
        bm = {
            **{
                k: t[k]
                for k in (
                    "input_ids",
                    "position_ids",
                    "advantages",
                    "rewards",
                    "branch_weights",
                    "parent_idx",
                    "euler_tin",
                    "euler_tout",
                    "leaf_node_indices",
                )
            },
            "response_mask": t["loss_mask"],
            "rollout_log_probs": t["rollout_logprobs"],
            **({"r3_experts": t["r3_experts"]} if "r3_experts" in t else {}),
        }
        return {
            "batch": bm,
            "non_tensor_batch": {"run_ids": list(self.run_ids), "uid": self.group_ids.tolist()},
            "meta_info": {
                "tokenizer": self.tokenizer.name,
                "dedup_ratio": self.dedup_ratio,
                "flat_tokens": self.flat_tokens,
                "prefixflow_prefix_nodes": self.prefixflow_prefix_nodes,
                "isoexec_digest": self.isoexec_digest.hex() if self.isoexec_digest else None,
                "flex_mask_mod": self.flex_mask_mod(device=device),
            },
        }

    def to_skyrl(self, device: Any = None, *, ids_dtype: str = "int64") -> dict[str, Any]:
        return self._fw_dict(device, ids_dtype, {"input_ids": "sequences", "rollout_logprobs": "action_log_probs"}, {})

    def to_prime_rl(self, device: Any = None, *, ids_dtype: str = "int64") -> dict[str, Any]:
        return self._fw_dict(
            device,
            ids_dtype,
            {"rollout_logprobs": "logprobs"},
            {"isoexec_digest": self.isoexec_digest.hex() if self.isoexec_digest else None},
        )

    def encode_mqtr_v2(self) -> bytes:
        return encode_mqtr_v2(self)

    @classmethod
    def from_mqtr_v2(cls, data: _Buf) -> TreePackedBatch:
        return decode_mqtr_v2(data)

    @classmethod
    def build(
        cls,
        tokenizer: TokenizerSpec,
        rollouts: Sequence[Mapping[str, Any]],
        advantage: str = "grpo",
        eps: float = DEFAULT_GRPO_EPS,
    ) -> TreePackedBatch:
        bs, r0_iso = len(rollouts), (rollouts[0].get("isoexec_digest") if rollouts else None)
        iso_d = normalize_content_hash(r0_iso) if r0_iso is not None else None
        r3_0 = next((r for r in rollouts if r.get("r3_experts") is not None), None)
        if r3_0 is not None:
            nl0, tk0, nexp = int(r3_0["r3_num_layers"]), int(r3_0["r3_top_k"]), int(r3_0.get("r3_num_experts", 0x10000))
            _chk(nl0 > 0 and tk0 > 0 and 0 < nexp <= 0x10000, "invalid R3 geometry", InvalidInputError)
            slots = nl0 * tk0
        else:
            nl0 = tk0 = slots = nexp = 0
        nodes, roots, leaves, groups, flat = [], [], [], {}, 0
        kind = advantage.strip().lower().replace("-", "_")
        batch_scope = _buffers.ADVANTAGE_KIND_CODES.get(kind) == _buffers.ADVANTAGE_KIND_CODES["reinforce_pp"]
        for ri, r in enumerate(rollouts):
            toks, lps, rew = r["tokens"], r.get("rollout_logprobs") or (), float(r.get("reward", 0.0))
            sl, mask = len(toks), ([1] * len(toks) if r.get("loss_mask") is None else r["loss_mask"])
            r_iso = normalize_content_hash(r["isoexec_digest"]) if r.get("isoexec_digest") is not None else None
            _chk(
                r_iso == iso_d and math.isfinite(rew) and len(mask) == sl and (not lps or len(lps) == sl),
                f"invalid rollout {ri}: metadata or length mismatch",
                InvalidInputError,
            )
            if slots:
                r3_e = r.get("r3_experts")
                _chk(
                    r3_e is not None
                    and len(r3_e) == sl * slots
                    and all(
                        int(r.get(k, exp)) == exp
                        for k, exp in (("r3_num_layers", nl0), ("r3_top_k", tk0), ("r3_num_experts", nexp))
                    )
                    and all(0 <= int(e) < nexp for e in r3_e),
                    f"invalid rollout {ri}: R3",
                    InvalidInputError,
                )
            else:
                _chk(
                    not any(r.get(k, 0) for k in ("r3_num_layers", "r3_top_k", "r3_num_experts")),
                    f"invalid rollout {ri}: R3 geometry without r3_experts",
                    InvalidInputError,
                )
            flat, cur = flat + sl, -1
            groups.setdefault(0 if batch_scope else int(r.get("group_id", 0)), []).append(ri)
            for pos, tok in enumerate(toks):
                ti, mb = int(tok), int(bool(mask[pos]))
                hlp, lpv = (1, float(lps[pos])) if (lps and mb) else (0, 0.0)
                _chk(not hlp or math.isfinite(lpv), "non-finite logprob", InvalidInputError)
                ch = roots if cur < 0 else nodes[cur][1]
                ins = bisect.bisect_left(ch, (ti, -1))
                while ins < len(ch) and ch[ins][0] == ti:
                    nd = nodes[ch[ins][1]]
                    row, offset = nd[6]
                    if nd[3] == mb and (
                        not slots
                        or all(
                            rollouts[row]["r3_experts"][offset * slots + j] == r3_e[pos * slots + j]
                            for j in range(slots)
                        )
                    ):
                        cur = ch[ins][1]
                        nd[2] += 1
                        if not nd[4] and hlp:
                            nd[4], nd[5] = 1, lpv
                        break
                    ins += 1
                else:
                    cur = len(nodes)
                    ch.insert(ins, (ti, cur))
                    nodes.append([ti, [], 1, mb, hlp, lpv, (ri, pos)])
            leaves.append(_U32_MAX if cur < 0 else cur)
        advs = [0.0] * bs
        for idxs in groups.values():
            for idx, a in zip(
                idxs, compute_group_advantages([float(rollouts[i].get("reward", 0.0)) for i in idxs], advantage, eps)
            ):
                advs[idx] = a
        den, a2d, pfx_n = float(max(bs, 1)), [_U32_MAX] * len(nodes), 0
        cols: list[list[Any]] = [[] for _ in range(10)]
        stack = [(rid, -1, 0) for _, rid in reversed(roots)]
        while stack:
            idx, p_dfs, depth = stack.pop()
            if p_dfs == -2:
                cols[4][idx] = len(cols[0]) - 1
                continue
            dfs, nd = len(cols[0]), nodes[idx]
            a2d[idx], pfx_n = dfs, pfx_n + int(nd[2] > 1)
            for j, val in enumerate((nd[0], depth, p_dfs, dfs, dfs, _clamp_f32(nd[2] / den), nd[3], nd[4], nd[5])):
                cols[j].append(val)
            if slots:
                cols[9].extend(rollouts[nd[6][0]]["r3_experts"][nd[6][1] * slots : (nd[6][1] + 1) * slots])
            stack.append((dfs, -2, 0))
            stack.extend((cid, dfs, depth + 1) for _, cid in reversed(nd[1]))
        r3_p, r3_bw = _bitpack_u32(cols[9])
        return cls(
            tokenizer,
            [format_run_id(r.get("run_id", i + 1)) for i, r in enumerate(rollouts)],
            [int(r.get("policy_version", 0)) for r in rollouts],
            *cols[:6],
            [_U32_MAX if a == _U32_MAX else a2d[a] for a in leaves],
            [int(r.get("group_id", 0)) for r in rollouts],
            [float(r.get("reward", 0.0)) for r in rollouts],
            advs,
            cols[6],
            cols[8],
            cols[7],
            r3_p,
            r3_bw,
            slots,
            iso_d,
            flat,
            pfx_n,
        )


_V2_RUN_NAMES = {"policy_versions", *(name for name, _ in _V2_RUN_COLS)}


def encode_mqtr_v2(batch: TreePackedBatch) -> bytes:
    nn, nr = len(batch.input_ids), len(batch.run_ids)
    for n, _ in _V2_ALL_COLS:
        _chk(len(getattr(batch, n)) == (nr if n in _V2_RUN_NAMES else nn), f"MQTR v2 column {n!r} length mismatch")
    mb = json.dumps(batch.tokenizer.to_wire_dict(), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    lp_b = _col_le(batch.rollout_logprobs, "f32")
    lp_u = memoryview(lp_b).cast(_U32_CODE) if _LE else struct.unpack(f"<{nn}I", lp_b)
    bf16, has_iso = bool(nn) and all((w & 0xFFFF) == 0 for w in lp_u), int(batch.isoexec_digest is not None)
    fl = (
        MQTR_FLAG_TREE_PACKED
        | (MQTR_FLAG_HAS_R3_ROUTING if batch.r3_slots_per_token else 0)
        | (MQTR_FLAG_BF16_LOGPROBS if bf16 else 0)
    )
    tot = (
        MQTR_V2_HDR
        + len(mb)
        + has_iso * 32
        + nn * (26 + (2 if bf16 else 4))
        + len(batch.r3_experts_packed)
        + nr * 40
        + MQTR_CHECKSUM_LEN
    )
    buf = bytearray(
        _HDR_V2_STRUCT.pack(
            MQTR_MAGIC,
            MQTR_VERSION_V2,
            fl,
            nn,
            nr,
            batch.prefixflow_prefix_nodes,
            batch.r3_slots_per_token,
            batch.r3_bit_width,
            has_iso,
            batch.flat_tokens,
            len(mb),
            len(batch.r3_experts_packed),
            tot,
        )
    )
    buf.extend(mb)
    if batch.isoexec_digest is not None:
        buf.extend(batch.isoexec_digest)
    for n, dt in (*_V2_NODE_COLS, ("loss_mask", "u8"), ("has_logprobs", "u8")):
        buf.extend(_col_le(getattr(batch, n), dt))
    buf.extend(struct.pack(f"<{nn}H", *(w >> 16 for w in lp_u)) if bf16 else lp_b)
    buf.extend(batch.r3_experts_packed)
    buf.extend(_pack_rids(batch.run_ids))
    for n, dt in (("policy_versions", "u64"), *_V2_RUN_COLS):
        buf.extend(_col_le(getattr(batch, n), dt))
    buf.extend(blake3_256(buf))
    return bytes(buf)


def _dec_bf16(raw: memoryview, nn: int) -> array.array[float]:
    if nn == 0:
        return array.array(_F32)
    return array.array(_F32, (_UNPACK_F32(struct.pack("<I", u << 16))[0] for u in struct.unpack(f"<{nn}H", raw)))


def _v2_valid(
    nn: int,
    lm: memoryview,
    hlp: memoryview,
    bw: Any,
    rlp: Any,
    rew: Any,
    adv: Any,
    par: Any,
    tin: Any,
    tout: Any,
    leaves: Any,
) -> bool:
    if bytes(lm).translate(None, b"\x00\x01") or bytes(hlp).translate(None, b"\x00\x01"):
        return False
    if any(not _all_fin32(c) for c in (bw, rlp, rew, adv)):
        return False
    for u in range(nn):
        if par[u] < -1 or par[u] >= u or tin[u] > tout[u] or tout[u] >= nn:
            return False
    return not any(lv != _U32_MAX and lv >= nn for lv in leaves)


def decode_mqtr_v2(data: Any, *, verify_checksum: bool | None = None) -> TreePackedBatch:
    mv = _as_mv(data)
    _chk(len(mv) >= MQTR_V2_HDR + MQTR_CHECKSUM_LEN and bytes(mv[:4]) == MQTR_MAGIC, "invalid MQTR v2 header")
    _, ver, fl, nn, nr, pfx_n, r3_s, r3_b, has_iso, flat_t, meta_l, r3_l, tot_l = _HDR_V2_STRUCT.unpack_from(mv, 0)
    end = len(mv) - MQTR_CHECKSUM_LEN
    cur = MQTR_V2_HDR
    _chk(
        ver == MQTR_VERSION_V2
        and bool(fl & MQTR_FLAG_TREE_PACKED)
        and not (fl & ~7)
        and has_iso <= 1
        and nn <= _I32_MAX
        and tot_l == len(mv),
        "corrupt MQTR v2 header",
    )
    if True if verify_checksum is None else bool(verify_checksum):
        _ver_b3(mv, end, "MQTR v2")

    def take(nb: int) -> memoryview:
        nonlocal cur
        _chk(cur + nb <= end, "MQTR v2 truncated")
        seg = mv[cur : cur + nb]
        cur += nb
        return seg

    tok = _dec_tok(take(meta_l), "MQTR v2")
    iso_d = bytes(take(32)) if has_iso else None
    nc = {n: _view_le(take(nn * 4), dt, nn) for n, dt in _V2_NODE_COLS}
    lm = take(nn)
    hlp = take(nn)
    rlp = _dec_bf16(take(nn * 2), nn) if (fl & MQTR_FLAG_BF16_LOGPROBS) else _view_le(take(nn * 4), "f32", nn)
    _chk(r3_l == _exp_r3(bool(fl & MQTR_FLAG_HAS_R3_ROUTING), nn, r3_s, r3_b, "MQTR v2"), "corrupt MQTR v2 R3 length")
    r3_p = bytes(take(r3_l))
    rids = _dec_rids(take(nr * 16), nr)
    pvers = _view_le(take(nr * 8), "u64", nr)
    rc = {n: _view_le(take(nr * 4), dt, nr) for n, dt in _V2_RUN_COLS}
    _chk(cur == end and pfx_n <= nn, "invalid MQTR v2 body bounds")
    _chk(
        _v2_valid(
            nn,
            lm,
            hlp,
            nc["branch_weights"],
            rlp,
            rc["rewards"],
            rc["advantages"],
            nc["parent_idx"],
            nc["euler_tin"],
            nc["euler_tout"],
            rc["leaf_node_indices"],
        ),
        "invalid MQTR v2 body",
    )
    return TreePackedBatch(
        tok,
        rids,
        pvers,
        **nc,
        **rc,
        loss_mask=lm,
        rollout_logprobs=rlp,
        has_logprobs=hlp,
        r3_experts_packed=r3_p,
        r3_bit_width=r3_b,
        r3_slots_per_token=r3_s,
        isoexec_digest=iso_d,
        flat_tokens=flat_t,
        prefixflow_prefix_nodes=pfx_n,
        _raw_buffer=mv,
    )


_V3_LP_FMTS = {0: ("fp32", 4), 1: ("bf16", 2), 2: ("fp16", 2), 3: ("fp64", 8)}
_V3_CORE_SECS = (
    ("input_ids", 3, "u32", False),
    ("position_ids", 4, "u32", False),
    ("parent_idx", 5, "i32", False),
    ("euler_tin", 6, "u32", False),
    ("euler_tout", 7, "u32", False),
    ("branch_weights", 8, "f32", False),
    ("loss_mask", 9, "u8", False),
    ("has_logprobs", 10, "u8", False),
    ("policy_versions", 14, "u64", True),
    ("leaf_node_indices", 15, "u32", True),
    ("group_ids", 16, "u32", True),
    ("rewards", 17, "f32", True),
    ("advantages", 18, "f32", True),
)
MqtrV3Header = namedtuple(
    "MqtrV3Header",
    "version header_len flags num_nodes num_rollouts prefixflow_prefix_nodes flat_tokens "
    "r3_slots_per_token r3_bit_width logprob_format topk_k block_sparse_block_size "
    "block_sparse_num_q_blocks kv_block_size num_sections section_dir_offset total_wire_bytes "
    "block_sparse_empty_blocks block_sparse_full_blocks block_sparse_partial_blocks",
)
TopKDistillLogprobs = namedtuple("TopKDistillLogprobs", "k token_ids logprobs tail_logprobs")


class KvPrefixHints(
    namedtuple(
        "KvPrefixHints",
        "block_size model_kv_sig tokenizer_hash seq_block_offsets block_hashes_bytes hash_ids",
        defaults=(None,),
    )
):
    __slots__ = ()

    def _h32(self, i: int) -> bytes:
        r = self.block_hashes_bytes.memoryview
        return bytes(r[i * 32 : (i + 1) * 32])

    @property
    def is_deduped(self) -> bool:
        return self.hash_ids is not None

    @property
    def unique_hashes_bytes(self) -> ZeroCopyBuffer:
        return self.block_hashes_bytes

    @property
    def total_blocks(self) -> int:
        return len(self.hash_ids) if self.hash_ids is not None else (len(self.block_hashes_bytes) // 32)

    @property
    def unique_block_count(self) -> int:
        return len(self.block_hashes_bytes) // 32

    @property
    def block_hashes(self) -> list[bytes]:
        uniq = [self._h32(i) for i in range(self.unique_block_count)]
        return [uniq[int(u)] for u in self.hash_ids.memoryview] if self.hash_ids is not None else uniq

    def seq_hashes(self, seq_idx: int) -> list[bytes]:
        offs = self.seq_block_offsets
        if seq_idx < 0 or seq_idx + 1 >= len(offs):
            return []
        lo = int(offs[seq_idx])
        hi = int(offs[seq_idx + 1])
        hids = self.hash_ids.memoryview if self.hash_ids is not None else None
        return [self._h32(int(hids[i]) if hids is not None else i) for i in range(lo, hi)]

    hashes_for_rollout = seq_hashes


class MqtrV3Batch(
    _TreeOpsMixin,
    namedtuple(
        "MqtrV3Batch",
        "header tokenizer run_ids input_ids position_ids parent_idx euler_tin euler_tout branch_weights "
        "node_adv_sum loss_mask has_logprobs rollout_logprobs policy_versions leaf_node_indices group_ids "
        "rewards advantages rollout_logprobs_f64 ref_logprobs topk_distill block_sparse_mask kv_prefix_hints "
        "r3_experts_packed r3_bit_width r3_slots_per_token gspo_seq_ratios isoexec_digest flat_tokens "
        "prefixflow_prefix_nodes logprob_format raw_buffer",
        defaults=(None, None, None, None, None, None, 0, 0, None, None, 0, 0, "fp32", None),
    ),
):
    __slots__ = ()
    _VIEWS = (
        "input_ids position_ids parent_idx euler_tin euler_tout branch_weights node_adv_sum loss_mask "
        "has_logprobs rollout_logprobs policy_versions leaf_node_indices group_ids rewards advantages "
        "ref_logprobs r3_experts_packed gspo_seq_ratios rollout_logprobs_f64"
    ).split()

    @property
    def _raw_buffer(self) -> Any:
        return self.raw_buffer

    @property
    def num_nodes(self) -> int:
        return len(self.input_ids)

    @property
    def num_rollouts(self) -> int:
        return len(self.run_ids)

    def to_views(self) -> dict[str, ZeroCopyBuffer]:
        views: dict[str, ZeroCopyBuffer] = {}
        for n in self._VIEWS:
            v = getattr(self, n)
            if v is not None:
                views[n] = v
        return views

    def verify_tim(
        self, trainer_logprobs: _SF, *, max_kl: float = 0.01, max_abs_diff: float = 1e-2, strict: bool = True
    ) -> dict[str, Any]:
        rlp = self.rollout_logprobs
        if rlp.dtype != "f32":
            rlp = _dec_v3_lp(rlp.memoryview.cast("B"), len(rlp), self.logprob_format, False)[0]
        return _verify_tim(
            rlp.memoryview,
            self.loss_mask.memoryview,
            self.has_logprobs.memoryview,
            trainer_logprobs,
            max_kl=max_kl,
            max_abs_diff=max_abs_diff,
            strict=strict,
        )


def _zc_le(sec: memoryview, dt: str, cnt: int) -> ZeroCopyBuffer:
    if _LE:
        out = object.__new__(ZeroCopyBuffer)
        out._mv = sec
        out.dtype = dt
        out._view = sec if dt == "u8" else sec.cast(_DTYPE_META[dt][4])
        return out
    return ZeroCopyBuffer(_view_le(sec, dt, cnt), dt)


def _req_sec(mv: memoryview, secs: _SecMap, sid: int, exp: int | None = None) -> memoryview:
    e = secs.get(sid)
    _chk(e is not None, f"missing MQTR v3 section {sid}")
    assert e is not None
    _chk(exp is None or e[1] == exp, f"MQTR v3 section {sid} len {e[1]} != {exp}")
    return mv[e[0] : e[0] + e[1]]


def _v3_col(
    mv: memoryview, secs: _SecMap, sid: int, dt: str, cnt: int, *, fin: bool = False, lbl: str = ""
) -> ZeroCopyBuffer:
    buf = _zc_le(_req_sec(mv, secs, sid, cnt * _DTYPE_META[dt][2]), dt, cnt)
    if fin:
        _chk((_all_fin64 if dt == "f64" else _all_fin32)(buf), f"non-finite {lbl} in MQTR v3")
    return buf


def parse_mqtr_v3_header(frame: Any, verify: bool = True) -> tuple[MqtrV3Header, _SecMap]:
    mv = _as_mv(frame)
    _chk(len(mv) >= MQTR_V3_HEADER_LEN + MQTR_CHECKSUM_LEN and bytes(mv[:4]) == MQTR_MAGIC, "invalid MQTR v3 header")
    (_, ver, hl, fl, nn, nr, pfx, flat, r3s, r3b, lp8, tk, bsz, bnq, kbs, nsec, doff, tot, be, bf, bp, _) = (
        _HDR_V3_STRUCT.unpack_from(mv, 0)
    )
    lpm = _V3_LP_FMTS.get(lp8)
    _chk(
        lpm is not None
        and ver == MQTR_VERSION_V3
        and hl == MQTR_V3_HEADER_LEN
        and bool(fl & MQTR_V3_FLAG_TREE_PACKED)
        and not (fl & ~_MQTR_V3_ALL_FLAGS)
        and doff == MQTR_V3_HEADER_LEN
        and tot == len(mv)
        and nn <= _I32_MAX,
        "corrupt MQTR v3 header",
    )
    assert lpm is not None
    bend = len(mv) - MQTR_CHECKSUM_LEN
    dend = MQTR_V3_HEADER_LEN + nsec * MQTR_V3_DIR_ENTRY_LEN
    _chk(dend <= bend, "MQTR v3 section directory out of bounds")
    if verify:
        _ver_b3(mv, bend, "MQTR v3", code="INTEGRITY_VIOLATION")
    secs = {}
    prev = dend
    for i in range(nsec):
        sid, _, ec, off, sl, _ = _DIR_V3_STRUCT.unpack_from(mv, MQTR_V3_HEADER_LEN + i * MQTR_V3_DIR_ENTRY_LEN)
        _chk(1 <= sid <= 33 and sid not in secs, f"invalid or duplicate MQTR v3 section id {sid}")
        _chk((off % MQTR_V3_SECTION_ALIGN) == 0 and off >= prev and off + sl <= bend, "MQTR v3 section bounds invalid")
        prev = off + sl
        secs[sid] = (off, sl, ec)
    hdr = MqtrV3Header(ver, hl, fl, nn, nr, pfx, flat, r3s, r3b, lpm[0], tk, bsz, bnq, kbs, nsec, doff, tot, be, bf, bp)
    return hdr, secs


def _dec_v3_lp(
    raw: memoryview, nn: int, fmt: str, keep64: bool, *, wire: bool = False
) -> tuple[ZeroCopyBuffer, ZeroCopyBuffer | None]:
    _chk(len(raw) == nn * {"fp32": 4, "bf16": 2, "fp16": 2, "fp64": 8}[fmt], "MQTR v3 rollout_logprobs length mismatch")
    if fmt == "fp32":
        return _zc_le(raw, "f32", nn), None
    # A wire-dtype column is only returned when it can alias the frame (little-endian hosts).
    if wire and _LE and fmt in ("bf16", "fp16"):
        return ZeroCopyBuffer(raw, "bf16" if fmt == "bf16" else "f16"), None
    if fmt == "bf16":
        return ZeroCopyBuffer(_dec_bf16(raw, nn), "f32"), None
    if fmt == "fp16":
        return ZeroCopyBuffer(array.array(_F32, struct.unpack(f"<{nn}e", raw) if nn else ()), "f32"), None
    f64 = _zc_le(raw, "f64", nn)
    _chk(_all_fin64(f64), "non-finite f64 logprob in MQTR v3")
    return ZeroCopyBuffer(array.array(_F32, (_clamp_f32(v) for v in f64)), "f32"), (f64 if keep64 else None)


def _node_adv_sum(nn: int, par: ZeroCopyBuffer, leaves: ZeroCopyBuffer, advs: ZeroCopyBuffer) -> ZeroCopyBuffer:
    ts = [0.0] * nn
    cs = [0.0] * nn
    for lv, av in zip(leaves, advs):
        leaf = int(lv)
        if leaf != _U32_MAX and leaf < nn:
            ts[leaf], cs[leaf] = _neumaier(ts[leaf], cs[leaf], float(av))
    out: array.array[float] = array.array(_F32, (0.0,)) * nn
    for u in range(nn - 1, -1, -1):
        out[u] = _clamp_f32(ts[u] + cs[u])
        p = int(par[u])
        if p >= 0:
            ts[p], cs[p] = _neumaier(ts[p], cs[p], ts[u])
            ts[p], cs[p] = _neumaier(ts[p], cs[p], cs[u])
    return ZeroCopyBuffer(out, "f32")


def _chk_csr(mv: memoryview, lo: int, hi: int, q: int, lbl: str) -> None:
    prev = -1
    for k in range(lo, hi):
        j = int(mv[k])
        _chk(j > prev and j <= q, f"MQTR v3 block_sparse_mask non-causal or unsorted {lbl}")
        prev = j


def _validate_block_sparse_mask(
    nn: int,
    m: int,
    bs: int,
    eb: int,
    pb: int,
    fb: int,
    kn: ZeroCopyBuffer,
    ki: ZeroCopyBuffer,
    fn: ZeroCopyBuffer,
    fi: ZeroCopyBuffer,
) -> None:
    _chk(not (nn > 0 and bs == 0) and m == (((nn + bs - 1) // bs) if (nn > 0 and bs > 0) else 0), "corrupt bsm grid")
    pm = kn.memoryview
    pim = ki.memoryview
    fm = fn.memoryview
    fim = fi.memoryview
    po = fo = 0
    for q in range(m):
        pe = po + int(pm[q])
        fe = fo + int(fm[q])
        _chk(pe <= pb and fe <= fb, "MQTR v3 block_sparse_mask row count overflow")
        _chk_csr(pim, po, pe, q, "kv_indices")
        _chk_csr(fim, fo, fe, q, "full_kv_indices")
        ip = po
        if_ = fo
        while ip < pe and if_ < fe:
            vp = int(pim[ip])
            vf = int(fim[if_])
            _chk(vp != vf, "MQTR v3 block_sparse_mask overlapping partial/full tile")
            ip, if_ = (ip + 1, if_) if vp < vf else (ip, if_ + 1)
        _chk((pe > po and int(pim[pe - 1]) == q) or (fe > fo and int(fim[fe - 1]) == q), "CSR missing diagonal")
        po = pe
        fo = fe
    _chk(po == pb and fo == fb, "MQTR v3 block_sparse_mask row count sum mismatch")


def _decode_v3_extras(hdr: MqtrV3Header, mv: memoryview, secs: _SecMap) -> tuple[Any, ...]:
    nn = hdr.num_nodes
    nr = hdr.num_rollouts
    fl = hdr.flags
    fin = True
    ref_lp = _v3_col(mv, secs, 20, "f32", nn, fin=fin, lbl="ref_lp") if (fl & MQTR_V3_FLAG_HAS_REF_LOGPROBS) else None
    topk = bsm = kv = None
    if fl & MQTR_V3_FLAG_HAS_TOPK_DISTILL:
        ku = hdr.topk_k
        _chk(ku > 0, "MQTR v3 topk_k must be > 0")
        topk = TopKDistillLogprobs(
            ku,
            _v3_col(mv, secs, 21, "u32", nn * ku),
            _v3_col(mv, secs, 22, "f32", nn * ku, fin=fin, lbl="TopK lp"),
            _v3_col(mv, secs, 23, "f32", nn, fin=fin, lbl="TopK tail"),
        )
    if fl & MQTR_V3_FLAG_HAS_BLOCK_SPARSE:
        m = hdr.block_sparse_num_q_blocks
        pb = hdr.block_sparse_partial_blocks
        fb = hdr.block_sparse_full_blocks
        bsz = hdr.block_sparse_block_size
        eb = hdr.block_sparse_empty_blocks
        _chk((not (m > 0 and bsz == 0) and eb + fb + pb == m * m), "corrupt block_sparse_mask counts")
        kn, ki, fn, fi = (_v3_col(mv, secs, s, "u32", c) for s, c in ((24, m), (25, pb), (26, m), (27, fb)))
        if fin:
            _validate_block_sparse_mask(nn, m, bsz, eb, pb, fb, kn, ki, fn, fi)
        bsm = BlockSparseTreeMask(m, bsz, kn, ki, fn, fi, eb, fb, pb)
    if fl & MQTR_V3_FLAG_HAS_KV_HINTS:
        kh = _req_sec(mv, secs, 28, 64)
        oraw = _req_sec(mv, secs, 29)
        ded = bool(fl & MQTR_V3_FLAG_KV_HINTS_DEDUP)
        _chk(hdr.kv_block_size != 0 and (len(oraw) % 4) == 0, "corrupt MQTR v3 KvPrefixHints")
        ob = _zc_le(oraw, "u32", len(oraw) // 4)
        hr = _req_sec(mv, secs, 32 if ded else 30)
        ir = _req_sec(mv, secs, 33) if ded else None
        _chk(len(ob) > 0 and (len(hr) % 32) == 0 and (ir is None or (len(ir) % 4) == 0), "corrupt KvPrefixHints")
        nh = len(hr) // 32
        ib = _zc_le(ir, "u32", len(ir) // 4) if ir is not None else None
        omv = ob.memoryview
        nt = len(ib) if ib is not None else nh
        _chk(
            (
                omv[0] == 0
                and omv[-1] == nt
                and all(omv[i + 1] >= omv[i] for i in range(len(omv) - 1))
                and (ib is None or all(int(u) < nh for u in ib.memoryview))
            ),
            "corrupt KvPrefixHints",
        )
        kv = KvPrefixHints(hdr.kv_block_size, bytes(kh[:32]), bytes(kh[32:64]), ob, ZeroCopyBuffer(hr, "u8"), ib)
    else:
        _chk(not (fl & MQTR_V3_FLAG_KV_HINTS_DEDUP), "MQTR v3 KV_HINTS_DEDUP set without HAS_KV_HINTS")
    gspo = _v3_col(mv, secs, 31, "f64", nr, fin=fin, lbl="gspo") if (fl & MQTR_V3_FLAG_HAS_GSPO_RATIOS) else None
    return ref_lp, topk, bsm, kv, gspo


def decode_mqtr_v3(frame: Any, verify: bool = True, *, logprobs: str = "f32") -> MqtrV3Batch:
    """Decode an MQTR v3 frame; columns are views into `frame` wherever the layout allows.

    `logprobs="wire"` returns `rollout_logprobs` in its wire dtype (bf16 or f16) as a view into the frame, ready for
    `torch.from_dlpack` without the f32 copy; the default `"f32"` widens it to float32. Both modes validate the decoded values.
    """
    _chk(logprobs in ("f32", "wire"), f"logprobs must be 'f32' or 'wire', got {logprobs!r}", InvalidInputError)
    mv = _as_mv(frame)
    hdr, secs = parse_mqtr_v3_header(mv, verify=False)
    if verify:
        _ver_b3(mv, len(mv) - MQTR_CHECKSUM_LEN, "MQTR v3", code="INTEGRITY_VIOLATION")
    nn = hdr.num_nodes
    nr = hdr.num_rollouts
    fl = hdr.flags
    tok = _dec_tok(_req_sec(mv, secs, 1), "MQTR v3")
    iso_d = bytes(_req_sec(mv, secs, 2, 32)) if (fl & MQTR_V3_FLAG_HAS_ISOEXEC) else None
    cols = {n: _v3_col(mv, secs, sid, dt, nr if is_r else nn) for n, sid, dt, is_r in _V3_CORE_SECS}
    lp_raw = _req_sec(mv, secs, 11)
    rlp, lp64 = _dec_v3_lp(
        lp_raw, nn, hdr.logprob_format, bool(fl & MQTR_V3_FLAG_HAS_ROLLOUT_LP64), wire=logprobs == "wire"
    )
    has_r3 = bool(fl & MQTR_V3_FLAG_HAS_R3_ROUTING)
    r3_len = _exp_r3(has_r3, nn, hdr.r3_slots_per_token, hdr.r3_bit_width, "MQTR v3")
    r3p = ZeroCopyBuffer(_req_sec(mv, secs, 12, r3_len), "u8") if has_r3 else None
    rids = _dec_rids(_req_sec(mv, secs, 13, nr * 16), nr)
    if fl & MQTR_V3_FLAG_HAS_NODE_ADV_SUM:
        nas = _v3_col(mv, secs, 19, "f32", nn, fin=True, lbl="node_adv_sum")
    else:
        nas = _node_adv_sum(nn, cols["parent_idx"], cols["leaf_node_indices"], cols["advantages"])
        _chk(_all_fin32(nas), "non-finite node_adv_sum in MQTR v3")
    _chk(
        (
            hdr.prefixflow_prefix_nodes <= nn
            and _v2_valid(
                nn,
                *(cols[k].memoryview for k in ("loss_mask", "has_logprobs", "branch_weights")),
                (rlp if rlp.dtype == "f32" else _dec_v3_lp(lp_raw, nn, hdr.logprob_format, False)[0]).memoryview,
                *(
                    cols[k].memoryview
                    for k in ("rewards", "advantages", "parent_idx", "euler_tin", "euler_tout", "leaf_node_indices")
                ),
            )
        ),
        "invalid MQTR v3 body values",
    )
    ref_lp, topk, bsm, kv, gspo = _decode_v3_extras(hdr, mv, secs)
    return MqtrV3Batch(
        hdr,
        tok,
        rids,
        *(cols[n] for n in ("input_ids", "position_ids", "parent_idx", "euler_tin", "euler_tout", "branch_weights")),
        nas,
        cols["loss_mask"],
        cols["has_logprobs"],
        rlp,
        *(cols[n] for n in ("policy_versions", "leaf_node_indices", "group_ids", "rewards", "advantages")),
        lp64,
        ref_lp,
        topk,
        bsm,
        kv,
        r3p,
        hdr.r3_bit_width,
        hdr.r3_slots_per_token,
        gspo,
        iso_d,
        hdr.flat_tokens,
        hdr.prefixflow_prefix_nodes,
        hdr.logprob_format,
        mv,
    )
