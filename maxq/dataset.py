"""S3 RL `ReplayBuffer` (`maxq.open`), PyTorch-compatible `MaxQTrainingDataset`, and MQIN/MQCG binary encoders."""

from __future__ import annotations
import array
import collections
import concurrent.futures
import math
import os
import struct
import sys
import uuid
from typing import Any, Callable, Iterator, Mapping, Sequence
from .client import MaxQClient
from .errors import InvalidInputError, TokenizerMismatchError, _chk
from .mqtr import DEFAULT_GRPO_EPS
from .types import (
    LogprobEncoding,
    LossMask,
    RunIdLike,
    StepInput,
    StepRole,
    TokenizerSpec,
    _CANON_UUID_RE,
    _U32_CODE,
    _uuid_bytes_to_str,
    format_run_id,
    normalize_content_hash,
    parse_run_id_u128,
)


def _no_worker_info() -> Any:
    return None


try:
    from torch.utils.data import (  # type: ignore[import-not-found]
        IterableDataset as _BaseDataset,
        get_worker_info as _get_worker_info,
    )
except ImportError:
    _BaseDataset = object  # type: ignore[assignment,misc]
    _get_worker_info = _no_worker_info  # type: ignore[assignment,misc]
_Map = Mapping[str, Any]
_OptS = str | None
_MQIN_V1_HDR = b"MQIN\x01\x00\x00\x00"
_LE = sys.byteorder == "little"
_U16M = 0xFFFF
_U32M = 0xFFFFFFFF
_U64M = (1 << 64) - 1
_U32_FORMATS = (_U32_CODE, "=" + _U32_CODE, "<" + _U32_CODE)
_U32_VIEW_FORMATS = (_U32_CODE, "=" + _U32_CODE, "<" + _U32_CODE, "i", "=i", "<i")
_F32_FORMATS = ("f", "=f", "<f")
_F64_FORMATS = ("d", "=d", "<d")
_MASK_FORMATS = ("B", "?")
_NORM_MASK_TBL = b"\x00" + b"\x01" * 255
_BIT8_TBL = tuple(bytes((b >> i) & 1 for i in range(8)) for b in range(256))
_STEP_V1 = struct.Struct("<BI").pack
_STEP_V2 = struct.Struct("<BBI").pack
_RL_META = struct.Struct("<IQB").pack
_RUN_V2_HDR = struct.Struct("<16sHH").pack
_RUN_V2_RL3 = struct.Struct("<HfIQBI").pack
_P16 = struct.Struct("<H").pack
_P32 = struct.Struct("<I").pack
_PF32 = struct.Struct("<f").pack
_P2H = struct.Struct("<HH").pack
_P3H = struct.Struct("<HHH").pack
_MQCG_HDR = struct.Struct("<4sHHI")
_MQCG_ITEM = struct.Struct("<BBQI")
_MQCG_CALL = struct.Struct("<IQI")
_ROLE_CODE = {
    **{m.value.lower(): i for i, m in enumerate(StepRole)},
    **{m.name.lower(): i for i, m in enumerate(StepRole)},
}
_FAST_ROLE_U8: dict[Any, int] = {
    **{i: i for i in range(256)},
    **{m: m.to_u8() for m in StepRole},
    **_ROLE_CODE,
}


def _role_u8(role: Any) -> int:
    if isinstance(role, int) and not isinstance(role, bool):
        _chk(0 <= role <= 0xFF, f"role code must be in 0..255, got {role}")
        return role
    return role.to_u8() if isinstance(role, StepRole) else _ROLE_CODE.get(str(role).strip().lower(), 3)


def _tok_bytes(tokens: Any) -> tuple[int, bytes | memoryview]:
    t = type(tokens)
    if t is bytes or t is bytearray:
        _chk(len(tokens) % 4 == 0, "raw token buffer length must be a multiple of 4")
        return len(tokens) // 4, memoryview(tokens)
    if _LE and t is not list and t is not tuple:
        try:
            mv = memoryview(tokens)
        except TypeError:
            mv = None
        if mv is not None and mv.ndim == 1 and mv.c_contiguous:
            if mv.itemsize == 4 and mv.format in _U32_VIEW_FORMATS:
                return len(mv), mv.cast("B")
            if mv.itemsize == 1 and mv.format == "B":
                _chk(len(mv) % 4 == 0, "raw token buffer length must be a multiple of 4")
                return len(mv) // 4, mv
    arr: array.array[int] = array.array(_U32_CODE, tokens)
    if not _LE:
        arr.byteswap()
    return len(arr), memoryview(arr).cast("B")


def _enc_loss_mask_obj(raw: LossMask, nt: int) -> bytes:
    if raw.uniform is not None:
        return (b"\x01" if raw.uniform else b"\x00") * nt
    if nt == 0:
        return b""
    active = min(nt, raw.bitmap_len)
    nbytes = (active + 7) >> 3
    if nbytes == 0:
        return b"\x00" * nt
    parts: list[bytes] = []
    for w in raw.bitmap_words:
        if len(parts) >= nbytes:
            break
        for shift in (0, 8, 16, 24, 32, 40, 48, 56):
            if len(parts) >= nbytes:
                break
            parts.append(_BIT8_TBL[(w >> shift) & 0xFF])
    out = b"".join(parts)[:active]
    if active < nt:
        return out + b"\x00" * (nt - active)
    return out


def _enc_mask(raw: Any, nt: int) -> bytes:
    t = type(raw)
    if t is bytes:
        if len(raw) != nt:
            raise InvalidInputError(f"loss_mask len {len(raw)} != num_tokens {nt}")
        return raw if not raw.translate(None, b"\x00\x01") else raw.translate(_NORM_MASK_TBL)
    if isinstance(raw, LossMask):
        return _enc_loss_mask_obj(raw, nt)
    if t is not list and t is not tuple:
        try:
            mv = memoryview(raw)
        except TypeError:
            mv = None
        if mv is not None and mv.ndim == 1 and mv.c_contiguous and mv.itemsize == 1 and mv.format in _MASK_FORMATS:
            if len(mv) != nt:
                raise InvalidInputError(f"loss_mask len {len(mv)} != num_tokens {nt}")
            rb = mv.tobytes()
            return rb if not rb.translate(None, b"\x00\x01") else rb.translate(_NORM_MASK_TBL)
        if isinstance(raw, (bytearray, memoryview)):
            bview = memoryview(raw).cast("B")
            if len(bview) != nt:
                raise InvalidInputError(f"loss_mask len {len(bview)} != num_tokens {nt}")
            rb = bview.tobytes()
            return rb if not rb.translate(None, b"\x00\x01") else rb.translate(_NORM_MASK_TBL)
    if len(raw) != nt:
        raise InvalidInputError(f"loss_mask len {len(raw)} != num_tokens {nt}")
    if nt == 0:
        return b""
    try:
        return bytes(raw).translate(_NORM_MASK_TBL)
    except (TypeError, ValueError):
        return bytes(1 if v else 0 for v in raw)


def _enc_lp_bf16_pure(mv_b: memoryview, nt: int) -> tuple[int, bytes | memoryview]:
    if _LE:
        mv_h = mv_b.cast("H")
        if mv_h[0] == 0 and mv_h[2 * (nt - 1)] == 0 and mv_h[2 * (nt >> 1)] == 0:
            if mv_h[0::2].tobytes().count(0) == 2 * nt:
                return 4, mv_h[1::2].tobytes()
        return 2, mv_b
    u32s = struct.unpack(f"<{nt}I", mv_b)
    if all((w & 0xFFFF) == 0 for w in u32s):
        return 4, struct.pack(f"<{nt}H", *(w >> 16 for w in u32s))
    return 2, mv_b


def _enc_lp_f32_pure(mv_b: memoryview, nt: int) -> tuple[int, bytes | memoryview]:
    # In IEEE-754 LE f32 bytes [b0, b1, b2, b3], non-finite iff b3 in {0x7F, 0xFF} and b2 >= 0x80.
    b3 = mv_b[3::4].tobytes()
    if b"\x7f" in b3 or b"\xff" in b3:
        for mark in (0x7F, 0xFF):
            pos = b3.find(mark)
            while pos != -1:
                _chk(mv_b[pos * 4 + 2] < 0x80, "non-finite logprob in MQIN v2 step")
                pos = b3.find(mark, pos + 1)
    return _enc_lp_bf16_pure(mv_b, nt)


def _enc_lp_view(raw: Any, nt: int) -> tuple[int, bytes | memoryview]:
    if raw is None:
        return 0, b""
    if isinstance(raw, LogprobEncoding):
        if raw.kind == "None":
            return 0, b""
        seq: Any = raw.values if raw.kind == "ExactF32" else raw.to_f32_list()
    else:
        seq = raw
    t = type(seq)
    mv_b: memoryview | None = None
    np_f32: Any = None
    if _LE and t is not list and t is not tuple:
        try:
            mv = memoryview(seq)
        except TypeError:
            mv = None
        if mv is not None and mv.ndim == 1 and mv.c_contiguous:
            if mv.itemsize == 4 and mv.format in _F32_FORMATS:
                if len(mv) != nt:
                    raise InvalidInputError(f"logprobs len {len(mv)} != num_tokens {nt}")
                if nt == 0:
                    return 0, b""
                mv_b = mv.cast("B")
                if t.__module__ == "numpy":
                    np_f32 = seq
            elif mv.itemsize == 8 and mv.format in _F64_FORMATS:
                if len(mv) != nt:
                    raise InvalidInputError(f"logprobs len {len(mv)} != num_tokens {nt}")
                if nt == 0:
                    return 0, b""
                if t.__module__ == "numpy":
                    np_f32 = seq.astype("<f4", copy=False)
                    mv_b = memoryview(np_f32).cast("B")
    if mv_b is None:
        if len(seq) != nt:
            raise InvalidInputError(f"logprobs len {len(seq)} != num_tokens {nt}")
        if nt == 0:
            return 0, b""
        try:
            arr = array.array("f", seq)
        except TypeError:
            arr = array.array("f", map(float, seq))
        if not _LE:
            arr.byteswap()
        mv_b = memoryview(arr).cast("B")
    if np_f32 is not None:
        if not (math.isfinite(float(np_f32.min())) and math.isfinite(float(np_f32.max()))):
            raise InvalidInputError("non-finite logprob in MQIN v2 step")
        return _enc_lp_bf16_pure(mv_b, nt)
    return _enc_lp_f32_pure(mv_b, nt)


def _enc_r3(raw: Any, nt: int, slots: int, nexp: int) -> bytes:
    _chk(len(raw) == nt * slots, f"r3_experts len {len(raw)} != {nt * slots}")
    for e in raw:
        _chk(
            not isinstance(e, bool) and isinstance(e, int) and 0 <= e <= _U16M and (nexp <= 0 or e < nexp),
            f"invalid r3 expert ID: {e!r}",
        )
    arr = array.array("H", raw)
    if not _LE:
        arr.byteswap()
    return arr.tobytes()


def _rid_u128(r: _Map) -> int:
    return parse_run_id_u128(r["run_id"]) if r.get("run_id") is not None else uuid.uuid4().int


def _rid_pair(r: _Map) -> tuple[str, bytes]:
    raw = r.get("run_id")
    if raw is None:
        b = bytearray(os.urandom(16))
        b[6] = (b[6] & 0x0F) | 0x40
        b[8] = (b[8] & 0x3F) | 0x80
        raw_b = bytes(b)
        return _uuid_bytes_to_str(raw_b), raw_b
    t = type(raw)
    if t is str and _CANON_UUID_RE(raw) is not None:
        return raw, bytes.fromhex(raw.replace("-", ""))
    if t is uuid.UUID:
        return str(raw), raw.bytes
    rid = parse_run_id_u128(raw)
    raw_b = rid.to_bytes(16, "big")
    return _uuid_bytes_to_str(raw_b), raw_b


def _extract_steps(r: _Map) -> list[tuple[Any, Any, Any, Any, Any]]:
    def from_m(m: _Map) -> tuple[Any, Any, Any, Any, Any]:
        lp = m.get("logprobs") if m.get("logprobs") is not None else m.get("rollout_logprobs")
        return (
            m.get("role", 3),
            m["tokens"] if "tokens" in m else m["input_ids"],
            m.get("loss_mask"),
            lp,
            m.get("r3_experts"),
        )

    rs = r.get("steps")
    if rs is None:
        return [from_m(r)]
    return [
        (s.role, s.tokens, s.loss_mask, s.logprobs, None)
        if isinstance(s, StepInput)
        else (from_m(s) if isinstance(s, Mapping) else (s[0], s[1], None, None, None))
        for s in rs
    ]


def _append_v1_steps(buf: bytearray, run: _Map) -> None:
    raw = run.get("steps")
    # A tuple already exposes the two fields v1 stores. Do not construct
    # sidecar tuples or materialize per-step array metadata in this case.
    if type(raw) in (tuple, list) and all(type(s) is tuple for s in raw):
        steps = raw
    else:
        steps = _extract_steps(run)
    extend = buf.extend
    extend(_P32(len(steps)))
    for step in steps:
        role, tokens = step[0], step[1]
        if type(role) is not int or not 0 <= role <= 255:
            role = _role_u8(role)
        if _LE and type(tokens) not in (list, tuple, bytes, bytearray):
            try:
                view = memoryview(tokens)
            except TypeError:
                view = None
            if (
                view is not None
                and view.ndim == 1
                and view.format in _U32_FORMATS
                and view.itemsize == 4
                and view.c_contiguous
            ):
                extend(_STEP_V1(role, len(view)))
                extend(view)
                continue
        nt, tb = _tok_bytes(tokens)
        extend(_STEP_V1(role, nt))
        extend(tb)


def _emit_v2_step(
    extend: Callable[[Any], None],
    raw_role: Any,
    raw_toks: Any,
    raw_mask: Any,
    raw_lp: Any,
    raw_r3: Any,
    has_r3: bool,
    slots: int,
    r3_e: int,
) -> None:
    nt, tb = _tok_bytes(raw_toks)
    if nt > _U32M:
        raise InvalidInputError("step token count exceeds u32")
    sf = 0
    mask_b: bytes = b""
    lp_b: bytes | memoryview = b""
    r3_b: bytes = b""
    if raw_mask is not None:
        mask_b = _enc_mask(raw_mask, nt)
        sf |= 1
    if raw_lp is not None:
        lpf, lp_b = _enc_lp_view(raw_lp, nt)
        if lpf:
            sf |= lpf
    if raw_r3 is not None and nt > 0:
        if not has_r3:
            raise InvalidInputError("step has r3_experts without run R3 config")
        r3_b = _enc_r3(raw_r3, nt, slots, r3_e)
        sf |= 8
    role_u8 = raw_role if (type(raw_role) is int and 0 <= raw_role <= 255) else _role_u8(raw_role)
    extend(_STEP_V2(role_u8, sf, nt))
    extend(tb)
    if sf & 1:
        extend(mask_b)
    if sf & 6:
        extend(lp_b)
    if sf & 8:
        extend(r3_b)


def encode_mqin_v1(rollouts: Sequence[_Map], *, dataset: str = "rl", model: str = "") -> tuple[bytearray, list[str]]:
    buf = bytearray(_MQIN_V1_HDR)
    extend = buf.extend
    rids: list[str] = []
    def_ds_b = str(dataset or "rl").encode()
    def_mod_b = str(model).encode()
    last_ds: Any = None
    last_ds_b = def_ds_b
    last_mod: Any = None
    last_mod_b = def_mod_b
    for r in rollouts:
        rid_str, rid_b = _rid_pair(r)
        rids.append(rid_str)
        raw_ds = r.get("dataset")
        if not raw_ds:
            ds_b = def_ds_b
        elif raw_ds == last_ds:
            ds_b = last_ds_b
        else:
            last_ds = raw_ds
            ds_b = str(raw_ds).encode()
            last_ds_b = ds_b
        raw_mod = r.get("model")
        if not raw_mod:
            mod_b = def_mod_b
        elif raw_mod == last_mod:
            mod_b = last_mod_b
        else:
            last_mod = raw_mod
            mod_b = str(raw_mod).encode()
            last_mod_b = mod_b
        rew = r.get("reward")
        extend(rid_b)
        extend(_P16(len(ds_b)))
        extend(ds_b)
        extend(_P16(len(mod_b)))
        extend(mod_b)
        extend(struct.pack("<Bf", 1, float(rew)) if (rew is not None and math.isfinite(float(rew))) else b"\x00")
        _append_v1_steps(buf, r)
    return buf, rids


_BATCH_DISALLOWED_RUN_KEYS = frozenset(
    {"isoexec_digest", "r3_num_layers", "r3_top_k", "r3_num_experts", "parent_run_id", "fork_step_idx"}
)
_BATCH_DISALLOWED_STEP_KEYS = frozenset({"r3_experts"})


def encode_mqin_v2(runs: Sequence[_Map], *, dataset: str = "rl", model: str = "") -> tuple[bytearray, list[str]]:
    _chk(len(runs) <= _U32M, "MQIN v2 run count exceeds u32")
    def_ds_b = str(dataset or "rl").encode()
    def_mod_b = str(model).encode()
    buf = bytearray(b"MQIN" + struct.pack("<HHI", 2, 0, len(runs)))
    extend = buf.extend
    rids: list[str] = []
    last_ds: Any = None
    last_ds_b = def_ds_b
    last_mod: Any = None
    last_mod_b = def_mod_b
    for r in runs:
        rid_str, rid_b = _rid_pair(r)
        rids.append(rid_str)
        raw_ds = r.get("dataset")
        if not raw_ds:
            ds_b = def_ds_b
        elif raw_ds == last_ds:
            ds_b = last_ds_b
        else:
            last_ds = raw_ds
            ds_b = str(raw_ds).encode()
            last_ds_b = ds_b
        raw_mod = r.get("model")
        if not raw_mod:
            mod_b = def_mod_b
        elif raw_mod == last_mod:
            mod_b = last_mod_b
        else:
            last_mod = raw_mod
            mod_b = str(raw_mod).encode()
            last_mod_b = mod_b
        raw_steps = r.get("steps")
        fast_dict_steps = type(raw_steps) is list
        has_step_r3 = False
        if fast_dict_steps:
            for s in raw_steps:
                if type(s) is not dict:
                    fast_dict_steps = False
                    break
                if "r3_experts" in s and s["r3_experts"] is not None:
                    has_step_r3 = True
        steps = None if fast_dict_steps else _extract_steps(r)
        n_steps = len(raw_steps) if fast_dict_steps else len(steps)  # type: ignore[arg-type]
        _chk(
            bool(ds_b) and len(ds_b) <= _U16M and len(mod_b) <= _U16M and n_steps <= _U32M,
            "MQIN v2 invalid",
        )
        rf = 0
        rew = 0.0
        gid = 0
        pver = 0
        iso_b = None
        par_rid = 0
        fstep = 0
        raw_rew = r.get("reward")
        if raw_rew is not None:
            rew = float(raw_rew)
            rf |= 1
            _chk(math.isfinite(rew), f"non-finite reward: {raw_rew!r}")
        raw_gid = r.get("group_id")
        raw_pver = r.get("policy_version")
        raw_iso = r.get("isoexec_digest")
        if raw_gid is not None or raw_pver is not None or raw_iso is not None:
            gid = int(raw_gid or 0)
            pver = int(raw_pver or 0)
            rf |= 2
            _chk(0 <= gid <= _U32M and 0 <= pver <= _U64M, "group_id or policy_version out of range")
            iso_b = normalize_content_hash(raw_iso) if raw_iso is not None else None
        r3_l = int(r.get("r3_num_layers") or 0)
        r3_k = int(r.get("r3_top_k") or 0)
        r3_e = int(r.get("r3_num_experts") or 0)
        if not fast_dict_steps:
            has_step_r3 = any(s[4] is not None for s in steps)  # type: ignore[union-attr]
        has_r3 = has_step_r3 or r3_l > 0 or r3_k > 0 or r3_e > 0
        if has_r3:
            _chk(1 <= r3_l <= _U16M and 1 <= r3_k <= _U16M and 0 <= r3_e <= _U16M, "invalid R3 geometry")
            rf |= 4
        raw_par = r.get("parent_run_id")
        if raw_par is not None:
            par_rid = parse_run_id_u128(raw_par)
            fstep = int(r.get("fork_step_idx") or 0)
            rf |= 8
            _chk(0 <= fstep <= _U32M, "fork_step_idx out of u32 range")
        extend(_RUN_V2_HDR(rid_b, rf, len(ds_b)))
        extend(ds_b)
        if rf == 3 and not mod_b and iso_b is None:
            extend(_RUN_V2_RL3(0, rew, gid, pver, 0, n_steps))
        else:
            extend(_P16(len(mod_b)))
            if mod_b:
                extend(mod_b)
            if rf & 1:
                extend(_PF32(rew))
            if rf & 2:
                extend(_RL_META(gid, pver, int(bool(iso_b))))
                if iso_b:
                    extend(iso_b)
            if rf & 4:
                extend(_P3H(r3_l, r3_k, r3_e))
            if rf & 8:
                extend(par_rid.to_bytes(16, "big"))
                extend(_P32(fstep))
            extend(_P32(n_steps))
        slots = r3_l * r3_k
        if fast_dict_steps:
            for s in raw_steps:
                lp = s.get("logprobs")
                if lp is None:
                    lp = s.get("rollout_logprobs")
                _emit_v2_step(
                    extend,
                    s.get("role", 3),
                    s["tokens"] if "tokens" in s else s["input_ids"],
                    s.get("loss_mask"),
                    lp,
                    s.get("r3_experts"),
                    has_r3,
                    slots,
                    r3_e,
                )
        else:
            for raw_role, raw_toks, raw_mask, raw_lp, raw_r3 in steps:  # type: ignore[union-attr]
                _emit_v2_step(extend, raw_role, raw_toks, raw_mask, raw_lp, raw_r3, has_r3, slots, r3_e)
    return buf, rids


def _prefetch(items: Sequence[Any], fn: Callable[[Any], Any], n: int, name: str = "maxq-prefetch") -> Iterator[Any]:
    if n <= 0 or len(items) <= 1:
        yield from (fn(it) for it in items)
        return
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=n, thread_name_prefix=name)
    pending: collections.deque[concurrent.futures.Future[Any]] = collections.deque()
    it = iter(items)
    try:
        for _ in range(n):
            nxt = next(it, None)
            if nxt is None:
                break
            pending.append(pool.submit(fn, nxt))
        while pending:
            fut = pending.popleft()
            nxt = next(it, None)
            if nxt is not None:
                pending.append(pool.submit(fn, nxt))
            yield fut.result()
    finally:
        for fut in pending:
            fut.cancel()
        pool.shutdown(wait=True, cancel_futures=True)


class ReplayBuffer:
    def __init__(
        self, prefix: str, client: MaxQClient, *, uri: _OptS = None, bucket: _OptS = None, owns_client: bool = False
    ) -> None:
        self.prefix = prefix
        self.client = client
        self.uri = uri or prefix
        self.bucket = bucket
        self._owns = owns_client
        self._run_ids = []

    def __enter__(self) -> ReplayBuffer:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owns:
            self.client.close()

    def push(
        self,
        rollouts: Sequence[_Map],
        *,
        dataset: str = "rl",
        model: str = "",
        compression_level: int = 3,
        seekable_v2: bool = True,
        mcap_v3: bool = False,
        append: bool = False,
        compact: bool = True,
        build_search: bool = True,
        dim: int = 128,
        mqin_v2: bool = False,
    ) -> dict[str, Any]:
        buf, rids = (encode_mqin_v2 if mqin_v2 else encode_mqin_v1)(rollouts, dataset=dataset, model=model)
        self._run_ids.extend(rids)
        return self.client.s3_ingest_mqin(
            self.prefix,
            buf,
            compression_level=compression_level,
            seekable_v2=seekable_v2,
            mcap_v3=mcap_v3,
            append=append,
            compact=compact,
            build_search=build_search,
            dim=dim,
        )

    def fork(
        self, forks_or_parent: Any, *, at_step: int = 0, token_len: int = 0, child_run_id: RunIdLike | None = None
    ) -> dict[str, Any]:
        if isinstance(forks_or_parent, Sequence) and not isinstance(forks_or_parent, str):
            specs = list(forks_or_parent)
        else:
            spec: dict[str, Any] = {
                "parent_run_id": format_run_id(forks_or_parent),
                "fork_step_idx": int(at_step),
                "fork_token_len": int(token_len),
            }
            if child_run_id is not None:
                spec["child_run_id"] = format_run_id(child_run_id)
            specs = [spec]
        return self.client.s3_fork(self.prefix, specs)

    def pack_tree(
        self,
        rollouts: Sequence[_Map] | None = None,
        *,
        run_ids: Sequence[RunIdLike] | None = None,
        advantage: str = "grpo",
        eps: float = DEFAULT_GRPO_EPS,
        tokenizer: TokenizerSpec | None = None,
    ) -> Any:
        return self.client.s3_pack_tree(
            self.prefix, rollouts=rollouts, run_ids=run_ids, advantage=advantage, eps=eps, tokenizer=tokenizer
        )

    def stream(
        self,
        rank: int = 0,
        world_size: int = 1,
        *,
        tree_pack: bool = True,
        batch_size: int = 32,
        prefetch: int = 2,
        run_ids: Sequence[RunIdLike] | None = None,
        advantage: str = "grpo",
        eps: float = DEFAULT_GRPO_EPS,
        tokenizer: TokenizerSpec | None = None,
        adapter: _OptS = None,
    ) -> Iterator[Any]:
        """Yield this rank's batches: `batch_size` runs per tree-packed batch, batches dealt round-robin across ranks.

        Run ids are `run_ids`, else the ids this buffer pushed, else every run in the namespace (`s3_run_ids`), so
        across all ranks each run is yielded exactly once. With `tree_pack=False` rank 0 yields one export of the
        whole namespace and the other ranks yield nothing; `run_ids` is rejected there because the export cannot be
        filtered and would silently return other runs.
        """
        _chk(world_size >= 1 and 0 <= rank < world_size and batch_size >= 1, "invalid stream args")
        if not tree_pack:
            _chk(run_ids is None, "run_ids requires tree_pack=True: a namespace export cannot be filtered by run")
            if rank == 0:
                yield self._adapt(self.client.s3_export(self.prefix), adapter)
            return
        ids: list[RunIdLike] = (
            list(run_ids)
            if run_ids is not None
            else (list(self._run_ids) if self._run_ids else list(self.client.s3_run_ids(self.prefix)))
        )
        chunks = [ids[j : j + batch_size] for j in range(0, len(ids), batch_size)]
        shard = [c for i, c in enumerate(chunks) if i % world_size == rank]

        def fetch(chunk: list[RunIdLike]) -> Any:
            b = self.pack_tree(run_ids=chunk, advantage=advantage, eps=eps, tokenizer=tokenizer)
            return self._adapt(b, adapter)

        yield from _prefetch(shard, fetch, prefetch, "maxq-replay-prefetch")

    @staticmethod
    def _adapt(batch: Any, adapter: _OptS) -> Any:
        return getattr(batch, f"to_{adapter}")() if adapter else batch


def open_buffer(
    uri: str,
    *,
    server: str = "http://127.0.0.1:8080",
    api_key: _OptS = None,
    tenant_id: _OptS = None,
    client: MaxQClient | None = None,
    timeout: float = 60.0,
    **kwargs: Any,
) -> ReplayBuffer:
    s = uri.strip()
    if s.startswith("s3://"):
        bucket, _, rest = s[5:].strip("/").partition("/")
        prefix = rest or bucket
    else:
        bucket = None
        prefix = s
    _chk(bool(prefix), f"invalid ReplayBuffer uri: {uri!r}")
    eff = client or MaxQClient(server, api_key=api_key, tenant_id=tenant_id, timeout=timeout, **kwargs)
    return ReplayBuffer(prefix, eff, uri=uri, bucket=bucket, owns_client=client is None)


def _mqcg_uint(v: Any, upper: int, label: str) -> int:
    _chk(not isinstance(v, bool) and isinstance(v, int) and 0 <= v <= upper, f"invalid MQCG {label}: {v!r}")
    return v


def _mqcg_len(n: int, label: str) -> int:
    _chk(n <= _U32M, f"MQCG {label} exceeds u32")
    return n


def _mqcg_pay(it: _Map) -> bytes | memoryview:
    raw = it.get("payload") if it.get("payload") is not None else it.get("text", "")
    if isinstance(raw, (bytes, bytearray)):
        return raw
    return raw.cast("B") if isinstance(raw, memoryview) else str(raw).encode("utf-8")


def _mqcg_vec(vals: Any, label: str) -> tuple[int, bytes | memoryview]:
    try:
        cnt, raw = _tok_bytes(vals)
    except (OverflowError, TypeError, ValueError) as exc:
        raise InvalidInputError(f"MQCG invalid {label}: {exc}") from exc
    return _mqcg_len(cnt, f"{label} count"), raw


def encode_mqcg_bin(sessions: Sequence[_Map]) -> bytearray:
    buf = bytearray(_MQCG_HDR.pack(b"MQCG", 1, 0, _mqcg_len(len(sessions), "num_sessions")))
    for s in sessions:
        rid = _rid_u128(s)
        fl = 0
        prid = 0
        pci = 0
        rew = 0.0
        if s.get("parent_run_id") is not None:
            prid = parse_run_id_u128(s["parent_run_id"])
            fl = fl | 1
            pci = 0 if s.get("parent_call_idx") is None else _mqcg_uint(s["parent_call_idx"], _U32M, "parent_call_idx")
        if s.get("eval_passed") is not None:
            fl |= 2 | (4 if bool(s["eval_passed"]) else 0)
        if s.get("reward") is not None:
            rew = float(s["reward"])
            fl = fl | 8
            _chk(math.isfinite(rew), f"MQCG non-finite reward: {s['reward']!r}")
        buf.extend(rid.to_bytes(16, "big") + bytes((fl,)))
        if fl & 1:
            buf.extend(prid.to_bytes(16, "big") + _P32(pci))
        if fl & 8:
            buf.extend(_PF32(rew))
        tags = s.get("eval_tags") or ()
        items = s.get("items") or ()
        calls = s.get("calls") or ()
        buf.extend(_P32(_mqcg_len(len(tags), "eval_tags count")))
        for tag in tags:
            tb = str(tag).encode("utf-8")
            buf.extend(_P32(_mqcg_len(len(tb), "eval_tag byte length")) + tb)
        buf.extend(_P32(_mqcg_len(len(items), "items count")))
        for it in items:
            ts = 0 if it.get("ts_ms") is None else _mqcg_uint(it["ts_ms"], _U64M, "item ts_ms")
            tool_b = str(it.get("tool_name") or "").encode("utf-8")
            pay_b = _mqcg_pay(it)
            buf.extend(
                _MQCG_ITEM.pack(
                    _role_u8(it.get("role", 3)),
                    int(bool(it.get("is_error"))),
                    ts,
                    _mqcg_len(len(tool_b), "tool_name byte length"),
                )
                + tool_b
                + _P32(_mqcg_len(len(pay_b), "payload byte length"))
                + bytes(pay_b)
            )
        buf.extend(_P32(_mqcg_len(len(calls), "calls count")))
        for c in calls:
            ci = 0 if c.get("call_idx") is None else _mqcg_uint(c["call_idx"], _U32M, "call_idx")
            cts = 0 if c.get("ts_ms") is None else _mqcg_uint(c["ts_ms"], _U64M, "call ts_ms")
            (ic, ib) = _mqcg_vec(c.get("input_items") or (), "input_items")
            (oc, ob) = _mqcg_vec(c.get("output_items") or (), "output_items")
            buf.extend(_MQCG_CALL.pack(ci, cts, ic) + bytes(ib) + _P32(oc) + bytes(ob))
    return buf


class MaxQTrainingDataset(_BaseDataset):  # type: ignore[misc]
    """Iterable (PyTorch-compatible) dataset of tree-packed GRPO batches read from an S3 namespace.

    A thin wrapper over `ReplayBuffer.stream`: run ids come from `run_ids` or, when omitted, every run in the
    namespace (`MaxQClient.s3_run_ids`, listed once per iteration); they are chunked by `runs_per_batch`, the chunks
    are dealt round-robin across DataLoader workers (each run is yielded once per epoch) and packed server-side by
    `/v1/s3/rl/pack-tree`.
    """

    def __init__(
        self,
        client: MaxQClient,
        prefix: str,
        tokenizer: TokenizerSpec,
        *,
        run_ids: Sequence[RunIdLike] | None = None,
        runs_per_batch: int = 32,
        advantage: str = "grpo",
        grpo_eps: float = DEFAULT_GRPO_EPS,
        prefetch: int = 2,
        to_torch: bool = False,
        to_numpy: bool = False,
        device: Any = None,
        max_tokens_per_batch: int | None = None,
        search_limit: int | None = None,
        grpo_advantages: bool | None = None,
        detect_shared_prefixes: bool = True,
        **criteria: Any,
    ) -> None:
        _chk(runs_per_batch >= 1 and prefetch >= 0 and not (to_torch and to_numpy), "invalid dataset options")
        self.criteria = criteria
        self.search_limit = search_limit
        self.max_tokens = max_tokens_per_batch
        self.detect_prefixes = detect_shared_prefixes
        self.flat = bool(
            criteria
            or search_limit is not None
            or max_tokens_per_batch is not None
            or grpo_advantages is not None
            or not detect_shared_prefixes
        )
        self.grpo = grpo_advantages if grpo_advantages is not None else advantage == "grpo"
        self.buffer = ReplayBuffer(prefix, client)
        self.tokenizer = tokenizer
        self.run_ids: list[RunIdLike] | None = list(run_ids) if run_ids is not None else None
        self.runs_per_batch = int(runs_per_batch)
        self.advantage = advantage
        self.grpo_eps = float(grpo_eps)
        self.prefetch = int(prefetch)
        self.to_torch = bool(to_torch)
        self.to_numpy = bool(to_numpy)
        self.device = device

    def _convert(self, batch: Any) -> Any:
        if batch.tokenizer != self.tokenizer:
            raise TokenizerMismatchError(
                "batch tokenizer mismatch", expected_tokenizer=self.tokenizer, actual_tokenizer=batch.tokenizer
            )
        if self.to_torch:
            return batch.to_torch(device=self.device)
        if self.to_numpy:
            return batch.to_numpy()
        return batch

    def __iter__(self) -> Iterator[Any]:
        info = _get_worker_info()
        rank = info.id if info is not None else 0
        world_size = info.num_workers if info is not None else 1
        if self.flat:
            yield from self._selected(rank, world_size)
            return
        batches = self.buffer.stream(
            rank,
            world_size,
            batch_size=self.runs_per_batch,
            prefetch=self.prefetch,
            run_ids=self.run_ids,
            advantage=self.advantage,
            eps=self.grpo_eps,
            tokenizer=self.tokenizer,
        )
        for batch in batches:
            yield self._convert(batch)

    def _selected(self, rank: int, world_size: int) -> Iterator[Any]:
        client, prefix = self.buffer.client, self.buffer.prefix
        meta = client.list_runs(prefix, limit=self.search_limit, **self.criteria)
        by_id = {r.run_id: r for r in meta}
        if self.run_ids is not None:
            ids = [format_run_id(i) for i in self.run_ids]
            meta = [by_id[i] for i in ids if i in by_id]
        batch = []
        tokens = 0
        idx = 0

        def fetch():
            return self._convert(
                client.export_training_batch(
                    prefix,
                    batch,
                    tokenizer=self.tokenizer,
                    max_tokens_per_batch=self.max_tokens,
                    grpo_advantages=self.grpo,
                    grpo_eps=self.grpo_eps,
                    detect_shared_prefixes=self.detect_prefixes,
                )
            )

        for run in meta:
            _chk(self.max_tokens is None or run.total_tokens <= self.max_tokens, "run exceeds batch token budget")
            if len(batch) == self.runs_per_batch or (
                self.max_tokens is not None and tokens + run.total_tokens > self.max_tokens
            ):
                if idx % world_size == rank:
                    yield fetch()
                idx += 1
                tokens = 0
                batch = []
            batch.append(run.run_id)
            tokens += run.total_tokens
        if batch and idx % world_size == rank:
            yield fetch()
