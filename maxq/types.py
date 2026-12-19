"""Core MaxQ domain models and serde-compatible wire DTOs."""

from __future__ import annotations
import array
import hashlib
import re
import struct
import sys
import time
import uuid
from collections import namedtuple
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, ClassVar, Mapping, Sequence, TypeAlias, TypeVar
from ._blake3 import _U32 as _U32_CODE, hash_with_domain
from .errors import InvalidInputError, _chk

AttrPrimitive: TypeAlias = str | int | float | bool
RunIdLike: TypeAlias = str | int | uuid.UUID
ZERO_HASH: bytes = b"\x00" * 32
_E = TypeVar("_E", bound=Enum)
_T = TypeVar("_T", bound="_WireModel")
_CANON_UUID_RE = re.compile(r"\A[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\Z").match
_U128_MAX: int = 1 << 128
_LIST = object()
_DICT = object()


def _fmt_uuid_hex(h: str) -> str:
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"


def _uuid_bytes_to_str(b: bytes) -> str:
    return _fmt_uuid_hex(b.hex())


def _uuid_u128_to_str(value: int) -> str:
    return _fmt_uuid_hex(f"{value:032x}")


def parse_run_id_u128(value: RunIdLike) -> int:
    if type(value) is str and _CANON_UUID_RE(value) is not None:
        return int(value.replace("-", ""), 16)
    if isinstance(value, uuid.UUID):
        return value.int
    if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < _U128_MAX:
        return value
    if isinstance(value, str):
        text = value.strip()
        try:
            return uuid.UUID(text).int
        except ValueError:
            if text.isdigit() and 0 <= int(text) < _U128_MAX:
                return int(text)
    raise InvalidInputError(f"invalid run_id: {value!r}")


def format_run_id(value: RunIdLike) -> str:
    if type(value) is str and _CANON_UUID_RE(value) is not None:
        return value
    if type(value) is int and 0 <= value < _U128_MAX:
        return _uuid_u128_to_str(value)
    try:
        return _uuid_u128_to_str(parse_run_id_u128(value))
    except InvalidInputError:
        if isinstance(value, str):
            return value.strip()
        raise


def run_id_to_path(value: RunIdLike) -> str:
    return format_run_id(value)


def normalize_content_hash(value: Any) -> bytes:
    try:
        if isinstance(value, (bytes, bytearray, memoryview)):
            raw = bytes(value)
        elif isinstance(value, str):
            hs = value.strip()
            raw = bytes.fromhex(hs[2:] if hs[:2].lower() == "0x" else hs)
        elif isinstance(value, Sequence):
            raw = bytes(value)
        else:
            raise TypeError(f"unsupported hash type: {type(value).__name__}")
    except (TypeError, ValueError) as exc:
        raise InvalidInputError(f"invalid content hash: {value!r}") from exc
    _chk(len(raw) == 32, f"content hash must be 32 bytes, got {len(raw)}")
    return raw


def _default_enum_normalizer(text: str) -> str:
    return text.strip().lower()


def _enum_from_wire(
    cls: type[_E], value: Any, aliases: Mapping[str, _E], normalizer: Callable[[str], str] = _default_enum_normalizer
) -> _E:
    if isinstance(value, cls):
        return value
    member = aliases.get(normalizer(value)) if isinstance(value, str) else None
    if member is not None:
        return member
    raise InvalidInputError(f"unknown {cls.__name__}: {value!r}")


def _str_dict(v: Any) -> dict[str, str]:
    return {str(k): str(val) for k, val in (v or {}).items()}


def _u32_array_from_le_bytes(raw: bytes | bytearray | memoryview) -> array.array[int]:
    arr: array.array[int] = array.array(_U32_CODE)
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def _fresh(val: Any) -> Any:
    if val is _LIST:
        return []
    return {} if val is _DICT else val


_MODEL_REGISTRY: dict[str, type[Any]] = {}
_CODE_DEC: dict[str, Callable[[Any], Any]] = {
    "i": int,
    "f": float,
    "s": str,
    "b": bool,
    "h": normalize_content_hash,
    "ds": _str_dict,
}


def _wm(name: str, spec: str, defaults: tuple[Any, ...] = ()) -> Any:
    cls = namedtuple(name, [t.split(":")[0] for t in spec.split()], defaults=defaults)
    cls._SPEC = spec  # type: ignore[attr-defined]
    return cls


class _WireModel:
    """Schema-driven wire deserializer mixin for immutable namedtuple DTOs."""

    _WIRE_DEFAULTS: ClassVar[dict[str, Any]] = {}
    _CAPTURE_EXTRA: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _MODEL_REGISTRY[cls.__name__] = cls

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        raw = super().__new__(cls, *args, **kwargs)  # type: ignore[call-arg]
        if any(v is _LIST or v is _DICT for v in raw):
            return super().__new__(cls, *(_fresh(v) for v in raw))  # type: ignore[call-arg]
        return raw

    @classmethod
    def _dec(cls, code: str, raw: Any) -> Any:
        c = code[:-1] if code.endswith("?") else code
        dec = _CODE_DEC.get(c)
        if dec is not None:
            return dec(raw)
        inner = _MODEL_REGISTRY.get(c)
        return (raw if isinstance(raw, inner) else inner.from_wire_dict(raw)) if inner is not None else raw

    @classmethod
    def from_wire_dict(cls: type[_T], data: Mapping[str, Any]) -> _T:
        defs = getattr(cls, "_field_defaults", {})
        known = set()
        kwargs = {}
        for tok in getattr(cls, "_SPEC", "").split():
            name, code = tok.split(":")
            if cls._CAPTURE_EXTRA and name == "extra":
                continue
            known.add(name)
            raw = data.get(name)
            if raw is None:
                if name in cls._WIRE_DEFAULTS:
                    kwargs[name] = _fresh(cls._WIRE_DEFAULTS[name])
                elif name in defs:
                    kwargs[name] = _fresh(defs[name])
                elif code.endswith("?"):
                    kwargs[name] = None
                elif name in data:
                    raise ValueError(f"{cls.__name__}.{name} cannot be None")
                else:
                    raise KeyError(name)
            else:
                kwargs[name] = cls._dec(code, raw)
        if cls._CAPTURE_EXTRA:
            kwargs["extra"] = {k: v for k, v in data.items() if k not in known}
        return cls(**kwargs)


class StepRole(str, Enum):
    SYSTEM = "System"
    DEVELOPER = "Developer"
    USER = "User"
    ASSISTANT = "Assistant"
    THINKING = "Thinking"
    TOOL_CALL = "ToolCall"
    TOOL_RESULT = "ToolResult"
    ENVIRONMENT = "Environment"

    @property
    def default_trainable(self) -> bool:
        return self in (StepRole.ASSISTANT, StepRole.THINKING, StepRole.TOOL_CALL)

    def to_wire(self) -> str:
        return self.value

    def to_u8(self) -> int:
        return _STEP_ROLE_U8[self]

    @classmethod
    def from_wire(cls, value: Any) -> StepRole | int:
        if isinstance(value, dict) and "Custom" in value:
            return int(value["Custom"])
        return _enum_from_wire(cls, value, _STEP_ROLE_ALIASES)


_STEP_ROLE_U8: dict[StepRole, int] = {m: i for i, m in enumerate(StepRole)}
_STEP_ROLE_ALIASES: dict[str, StepRole] = {
    **{m.value.lower(): m for m in StepRole},
    **{m.name.lower(): m for m in StepRole},
    "reasoning": StepRole.THINKING,
    "tool": StepRole.TOOL_RESULT,
    "env": StepRole.ENVIRONMENT,
}


class TokenizerSpec(
    _WireModel, _wm("TokenizerSpec", "name:s vocab_size:i tokenizer_hash:h chat_template_hash:h?", (None,))
):
    __slots__ = ()

    def __new__(cls, name: str, vocab_size: int, tokenizer_hash: Any, chat_template_hash: Any = None) -> TokenizerSpec:
        _chk(
            isinstance(name, str) and bool(name) and 0 <= vocab_size <= 0xFFFFFFFF,
            f"invalid TokenizerSpec({name!r}, {vocab_size})",
        )
        ct = normalize_content_hash(chat_template_hash) if chat_template_hash is not None else None
        return super().__new__(cls, name, vocab_size, normalize_content_hash(tokenizer_hash), ct)

    @classmethod
    def from_spec_bytes(
        cls, name: str, vocab_size: int, spec_bytes: bytes, chat_template_bytes: bytes | None = None
    ) -> TokenizerSpec:
        ct = (
            hash_with_domain(b"maxq:chat_template:v1", chat_template_bytes) if chat_template_bytes is not None else None
        )
        return cls(name, vocab_size, hash_with_domain(b"maxq:tokenizer:v1", spec_bytes), ct)

    @classmethod
    def standard(cls, name: str, vocab_size: int) -> TokenizerSpec:
        return cls.from_spec_bytes(name, vocab_size, f"{name}:{vocab_size}".encode("utf-8"))

    def with_chat_template(self, template_bytes: bytes) -> TokenizerSpec:
        return self._replace(chat_template_hash=hash_with_domain(b"maxq:chat_template:v1", template_bytes))

    @property
    def tokenizer_hash_hex(self) -> str:
        return self.tokenizer_hash.hex()

    @property
    def chat_template_hash_hex(self) -> str | None:
        return None if self.chat_template_hash is None else self.chat_template_hash.hex()

    def fingerprint(self) -> str:
        ct = f":ct={self.chat_template_hash_hex}" if self.chat_template_hash is not None else ""
        return f"{self.tokenizer_hash_hex}{ct}:v={self.vocab_size}"

    def to_wire_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "vocab_size": int(self.vocab_size),
            "tokenizer_hash": list(self.tokenizer_hash),
            "chat_template_hash": list(self.chat_template_hash) if self.chat_template_hash is not None else None,
        }


class LossMask(namedtuple("LossMask", "uniform bitmap_len bitmap_words", defaults=(None, 0, ()))):
    __slots__ = ()

    @classmethod
    def all_zero(cls) -> LossMask:
        return cls(uniform=False)

    @classmethod
    def all_one(cls) -> LossMask:
        return cls(uniform=True)

    @classmethod
    def from_bools(cls, flags: Sequence[bool | int]) -> LossMask:
        if not flags:
            return cls(uniform=False)
        first = bool(flags[0])
        if all(bool(f) == first for f in flags):
            return cls(uniform=first)
        words = [0] * ((len(flags) + 63) // 64)
        for idx, flag in enumerate(flags):
            if flag:
                words[idx >> 6] |= 1 << (idx & 63)
        return cls(None, len(flags), tuple(words))

    def to_list(self, length: int) -> list[int]:
        if self.uniform is not None:
            return [int(self.uniform)] * length
        return [0 if i >= self.bitmap_len else ((self.bitmap_words[i >> 6] >> (i & 63)) & 1) for i in range(length)]


class LogprobEncoding(namedtuple("LogprobEncoding", "kind values q_min q_scale", defaults=("None", (), 0.0, 0.0))):
    __slots__ = ()

    @classmethod
    def none(cls) -> LogprobEncoding:
        return cls("None")

    @classmethod
    def exact_f32(cls, values: Sequence[float]) -> LogprobEncoding:
        return cls("ExactF32", tuple(float(v) for v in values)) if values else cls.none()

    @classmethod
    def compact_f16(cls, raw_bits: Sequence[int]) -> LogprobEncoding:
        return cls("CompactF16", tuple(int(v) & 0xFFFF for v in raw_bits)) if raw_bits else cls.none()

    def to_f32_list(self) -> list[float]:
        if self.kind in ("None", "ExactF32"):
            return [float(v) for v in self.values]
        if self.kind == "CompactF16":
            return [struct.unpack("<e", struct.pack("<H", int(b) & 0xFFFF))[0] for b in self.values]
        if self.kind == "QuantizedI16":
            return [self.q_min + (int(q) + 32768) * self.q_scale for q in self.values]
        raise InvalidInputError(f"unknown LogprobEncoding: {self.kind!r}")


@dataclass
class StepInput:
    role: StepRole | str
    tokens: list[int]
    timestamp_ns: int = field(default_factory=time.time_ns)
    latency_us: int = 0
    reward: float | None = None
    tool_calls: list[ToolCallSpan] = field(default_factory=list)
    attributes: dict[str, AttrPrimitive] = field(default_factory=dict)
    loss_mask: Any = None
    logprobs: Any = None
    kv_cache_hash: bytes | str | None = None


class ToolCallSpan(namedtuple("ToolCallSpan", "name token_start token_len call_id exit_code", defaults=(None, None))):
    __slots__ = ()


class S3RebuildResult(
    namedtuple(
        "S3RebuildResult", "run_id token_count step_count tokens_bytes merkle_root s3_requests server_us wall_ms"
    )
):
    __slots__ = ()

    @property
    def tokens_array(self) -> array.array[int]:
        return _u32_array_from_le_bytes(self.tokens_bytes)

    @property
    def sha256_hex(self) -> str:
        return hashlib.sha256(self.tokens_bytes).hexdigest()


class DiffSegment(namedtuple("DiffSegment", "left_token_range right_token_range left_tokens right_tokens")):
    """Half-open token ranges `[start, end)` of a divergent window, with its tokens when requested."""

    __slots__ = ()


class DiffResult(
    namedtuple(
        "DiffResult",
        "left_run_id right_run_id identical shared_prefix_tokens "
        "shared_suffix_tokens left_total_tokens right_total_tokens divergent_segments",
    )
):
    __slots__ = ()

    @property
    def first_mismatch(self) -> int | None:
        return None if self.identical else self.shared_prefix_tokens


class LcpMatch(namedtuple("LcpMatch", "run_id matched_prefix_tokens")):
    __slots__ = ()


S3ExportResult = namedtuple(
    "S3ExportResult", "total_runs total_tokens cu_seqlens tokens_bytes s3_bytes_read server_us wall_ms"
)
