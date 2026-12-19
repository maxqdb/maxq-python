"""Client-side ATIF (v1.1-v1.8 and v2.0) reader, writer, upgrade, and context-graph projection.

Supports legacy ATIF-v1.x single-JSON trajectories alongside native lossless ATIF-v2.0 NDJSON streams
(`.atif.jsonl` trajectories and `.atif-e.jsonl` live events), portable `.atif.tar` / `.atif.tar.zst`
archives with content-addressed `blobs/sha256/` SHA-256 verification, lossless v1 -> v2 upgrade,
canonical ATIF-v2.0 NDJSON export, and MaxQ context-graph (`.mtcg`) session conversion.
"""

from __future__ import annotations

import copy
import datetime
import hashlib
import importlib
import io
import json
import math
import os
import tarfile
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import IntegrityError, InvalidInputError, _chk
from .otel import _stable_rid

DEFAULT_ATIF_SCHEMA_VERSION = "ATIF-v1.6"
ATIF_SCHEMA_PREFIX = "ATIF-v1."
ATIF_V2_SCHEMA_VERSION = "ATIF-v2.0"
ATIF_V1_COMPAT_EXT = "com.harborframework.v1"
ATIF_V2_DOCUMENT_TYPES = frozenset({"trajectories", "events"})
ATIF_V2_EXECUTORS = frozenset({"client", "environment", "provider", "external"})
ATIF_V2_COMPACTION_BOUNDARIES = frozenset({"replace", "append", "truncate"})
ATIF_V2_RECORD_TYPES = frozenset(
    {
        "meta",
        "session",
        "session_start",
        "trajectory",
        "step",
        "action_start",
        "action_end",
        "compaction",
        "session_end",
        "event",
        "extension",
    }
)
_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
_DEFAULT_MAX_ARCHIVE_BYTES = 256 << 20
_U32_MAX = 0xFFFFFFFF
_ROLE_SYSTEM = 0
_ROLE_USER = 2
_ROLE_ASSISTANT = 3
_ROLE_THINKING = 4
_ROLE_TOOL_CALL = 5
_ROLE_TOOL_RESULT = 6
_HEX_LOWER = frozenset("0123456789abcdef")


class AtifSource(str, Enum):
    SYSTEM = "system"
    USER = "user"
    AGENT = "agent"


class AtifDocumentType(str, Enum):
    TRAJECTORIES = "trajectories"
    EVENTS = "events"


class AtifExecutor(str, Enum):
    CLIENT = "client"
    ENVIRONMENT = "environment"
    PROVIDER = "provider"
    EXTERNAL = "external"


def _req_map(value: Any, ctx: str) -> Mapping[str, Any]:
    _chk(isinstance(value, Mapping), f"{ctx}: expected an object, got {type(value).__name__}")
    return value


def _opt_map(value: Any, ctx: str) -> dict[str, Any] | None:
    if value is None:
        return None
    return copy.deepcopy(dict(_req_map(value, ctx)))


def _req_str(value: Any, ctx: str) -> str:
    _chk(isinstance(value, str), f"{ctx}: expected a string, got {type(value).__name__}")
    return value


def _opt_str(value: Any, ctx: str) -> str | None:
    if value is None:
        return None
    return _req_str(value, ctx)


def _req_int(value: Any, ctx: str) -> int:
    _chk(isinstance(value, int) and not isinstance(value, bool), f"{ctx}: expected an int, got {value!r}")
    return value


def _opt_int(value: Any, ctx: str) -> int | None:
    if value is None:
        return None
    return _req_int(value, ctx)


def _opt_bool(value: Any, ctx: str) -> bool | None:
    if value is None:
        return None
    _chk(isinstance(value, bool), f"{ctx}: expected a bool, got {type(value).__name__}")
    return value


def _opt_float(value: Any, ctx: str) -> float | None:
    if value is None:
        return None
    _chk(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        f"{ctx}: expected a number, got {type(value).__name__}",
    )
    val = float(value)
    _chk(math.isfinite(val), f"{ctx}: non-finite number {value!r}")
    return val


def _req_list(value: Any, ctx: str) -> Sequence[Any]:
    _chk(isinstance(value, list), f"{ctx}: expected a list, got {type(value).__name__}")
    return value


def _alias(m: Mapping[str, Any], name: str, alias: str, ctx: str) -> Any:
    """Read a field that older ATIF versions spell differently; both spellings must agree when present."""
    current = m.get(name)
    legacy = m.get(alias)
    _chk(current is None or legacy is None or current == legacy, f"{ctx}: conflict between '{name}' and '{alias}'")
    return current if current is not None else legacy


def _parse_source(value: Any, ctx: str) -> AtifSource:
    if isinstance(value, AtifSource):
        return value
    try:
        return AtifSource(value)
    except ValueError as exc:
        raise InvalidInputError(f"{ctx}: unknown ATIF source {value!r}") from exc


def _parse_v2_source(m: Mapping[str, Any], ctx: str) -> AtifSource:
    src = m.get("source")
    role = m.get("role")
    if src is not None and role is not None:
        s_norm = _norm_v2_source_val(src, f"{ctx}.source")
        r_norm = _norm_v2_source_val(role, f"{ctx}.role")
        _chk(s_norm is r_norm, f"{ctx}: conflict between 'source' and 'role'")
        return s_norm
    raw = src if src is not None else role
    return _norm_v2_source_val(raw, f"{ctx}.source")


def _norm_v2_source_val(value: Any, ctx: str) -> AtifSource:
    if isinstance(value, AtifSource):
        return value
    _chk(isinstance(value, str), f"{ctx}: expected a string, got {type(value).__name__}")
    low = value.lower()
    if low == "assistant":
        return AtifSource.AGENT
    return _parse_source(low, ctx)


def _parse_message(value: Any, ctx: str) -> str | list[Any]:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    parts = _req_list(value, ctx)
    for i, part in enumerate(parts):
        _req_map(part, f"{ctx}[{i}]")
    return copy.deepcopy(list(parts))


def atif_message_to_plain_text(message: str | Sequence[Mapping[str, Any]]) -> str:
    """Flatten an ATIF message: text parts as text, image parts as `[image:<media_type>:<path>]`, others as JSON."""
    if isinstance(message, str):
        return message
    lines = []
    for part in message:
        source = part.get("source")
        if isinstance(part.get("text"), str):
            lines.append(part["text"])
        elif isinstance(source, Mapping) and isinstance(source.get("media_type"), str) and "path" in source:
            lines.append(f"[{part.get('type', 'image')}:{source['media_type']}:{source['path']}]")
        elif isinstance(source, Mapping) and isinstance(source.get("media_type"), str) and "uri" in source:
            lines.append(f"[{part.get('type', 'image')}:{source['media_type']}:{source['uri']}]")
        else:
            lines.append(json.dumps(part, separators=(",", ":"), ensure_ascii=False))
    return "\n".join(lines)


@dataclass
class AtifAgent:
    name: str
    version: str
    model_name: str | None = None

    @classmethod
    def from_dict(cls, data: Any) -> AtifAgent:
        m = _req_map(data, "AtifAgent")
        name = _req_str(m.get("name"), "AtifAgent.name")
        version = _req_str(m.get("version"), "AtifAgent.version")
        return cls(name, version, _opt_str(m.get("model_name"), "AtifAgent.model_name"))


@dataclass
class AtifToolCall:
    tool_call_id: str
    function_name: str
    arguments: Any = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Any) -> AtifToolCall:
        m = _req_map(data, "AtifToolCall")
        call_id = _req_str(m.get("tool_call_id"), "AtifToolCall.tool_call_id")
        name = _req_str(_alias(m, "function_name", "name", "AtifToolCall"), "AtifToolCall.function_name")
        return cls(call_id, name, copy.deepcopy(m.get("arguments", {})))


@dataclass
class AtifObservationResult:
    source_call_id: str | None = None
    content: str | list[Any] = ""
    subagent_session_ids: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Any) -> AtifObservationResult:
        m = _req_map(data, "AtifObservationResult")
        call_id = _alias(m, "source_call_id", "tool_call_id", "AtifObservationResult")
        refs = _req_list(m.get("subagent_trajectory_ref") or [], "AtifObservationResult.subagent_trajectory_ref")
        sessions = []
        for i, ref in enumerate(refs):
            ctx = f"AtifObservationResult.subagent_trajectory_ref[{i}]"
            sessions.append(_req_str(_req_map(ref, ctx).get("session_id"), f"{ctx}.session_id"))
        content = _parse_message(m.get("content"), "AtifObservationResult.content")
        return cls(_opt_str(call_id, "AtifObservationResult.source_call_id"), content, sessions)


@dataclass
class AtifStep:
    step_id: int
    source: AtifSource
    message: str | list[Any] = ""
    timestamp: str | None = None
    model_name: str | None = None
    reasoning_content: str | None = None
    tool_calls: list[AtifToolCall] = field(default_factory=list)
    observations: list[AtifObservationResult] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Any) -> AtifStep:
        m = _req_map(data, "AtifStep")
        step_id = m.get("step_id")
        _chk(isinstance(step_id, int) and not isinstance(step_id, bool), f"AtifStep.step_id: invalid {step_id!r}")
        calls = [AtifToolCall.from_dict(c) for c in _req_list(m.get("tool_calls") or [], "AtifStep.tool_calls")]
        observation = m.get("observation")
        results: list[AtifObservationResult] = []
        if observation is not None:
            raw = _req_list(_req_map(observation, "AtifStep.observation").get("results"), "AtifObservation.results")
            results = [AtifObservationResult.from_dict(r) for r in raw]
        return cls(
            step_id,
            _parse_source(m.get("source"), "AtifStep.source"),
            _parse_message(m.get("message"), "AtifStep.message"),
            _opt_str(m.get("timestamp"), "AtifStep.timestamp"),
            _opt_str(m.get("model_name"), "AtifStep.model_name"),
            _opt_str(m.get("reasoning_content"), "AtifStep.reasoning_content"),
            calls,
            results,
        )

    def validate(self) -> None:
        _chk(
            not isinstance(self.step_id, bool) and isinstance(self.step_id, int) and 1 <= self.step_id <= _U32_MAX,
            f"invalid ATIF step_id: {self.step_id!r}",
        )
        for call in self.tool_calls:
            _chk(bool(call.tool_call_id) and bool(call.function_name), "invalid ATIF tool_call")
        for result in self.observations:
            _chk(all(result.subagent_session_ids), "empty subagent session_id")


@dataclass
class AtifTrajectory:
    session_id: str
    agent: AtifAgent
    steps: list[AtifStep] = field(default_factory=list)
    schema_version: str = DEFAULT_ATIF_SCHEMA_VERSION
    reward: float | None = None

    @classmethod
    def from_dict(cls, data: Any) -> AtifTrajectory:
        m = _req_map(data, "AtifTrajectory")
        _chk(m.get("agent") is not None, "AtifTrajectory.agent: required field missing")
        steps = [AtifStep.from_dict(s) for s in _req_list(m.get("steps") or [], "AtifTrajectory.steps")]
        version = m.get("schema_version")
        if version is None:
            version = DEFAULT_ATIF_SCHEMA_VERSION
        extra = m.get("extra")
        reward = None
        if isinstance(extra, Mapping) and extra.get("reward") is not None:
            reward = float(extra["reward"])
        return cls(
            _req_str(m.get("session_id"), "AtifTrajectory.session_id"),
            AtifAgent.from_dict(m["agent"]),
            steps,
            _req_str(version, "AtifTrajectory.schema_version"),
            reward,
        )

    @classmethod
    def from_json_str(cls, raw: str) -> AtifTrajectory:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise InvalidInputError(f"ATIF JSON parse failed: {exc}") from exc
        return cls.from_dict(data)

    def schema_minor_version(self) -> int | None:
        if not self.schema_version.startswith(ATIF_SCHEMA_PREFIX):
            return None
        minor = self.schema_version[len(ATIF_SCHEMA_PREFIX) :]
        if minor and minor.isascii() and minor.isdigit() and int(minor) >= 1:
            return int(minor)
        return None

    def validate(self) -> None:
        _chk(self.schema_minor_version() is not None, f"unsupported ATIF schema_version: {self.schema_version!r}")
        _chk(bool(self.session_id and self.agent.name and self.agent.version), "ATIF session/agent fields required")
        _chk(self.reward is None or math.isfinite(self.reward), f"non-finite ATIF reward: {self.reward!r}")
        for i, step in enumerate(self.steps):
            _chk(step.step_id == i + 1, f"ATIF steps must be contiguous 1-based; expected {i + 1}")
            step.validate()


def _extra_fields(m: Mapping[str, Any], known: frozenset[str]) -> dict[str, Any]:
    return {k: copy.deepcopy(v) for k, v in m.items() if k not in known}


def _parse_sha256_hex(value: str, ctx: str) -> str:
    text = value.strip()
    if text.startswith("urn:sha256:"):
        text = text[len("urn:sha256:") :]
    elif text.startswith("sha256:"):
        text = text[len("sha256:") :]
    _chk(
        len(text) == 64 and all(ch in _HEX_LOWER for ch in text),
        f"{ctx}: invalid sha256 digest {value!r}",
        IntegrityError,
    )
    return text


def _blob_path_sha256(path: str) -> str | None:
    norm = path.lstrip("./")
    if not norm.startswith("blobs/sha256/"):
        return None
    tail = norm[len("blobs/sha256/") :]
    parts = tail.split("/")
    if len(parts) == 1:
        return _parse_sha256_hex(parts[0], f"blob path {path!r}")
    if len(parts) == 2:
        shard, digest = parts
        hex_digest = _parse_sha256_hex(digest, f"blob path {path!r}")
        _chk(
            len(shard) == 2 and shard == hex_digest[:2],
            f"blob path {path!r}: shard prefix {shard!r} does not match digest",
            IntegrityError,
        )
        return hex_digest
    raise IntegrityError(f"invalid ATIF blob path: {path!r}")


def _validate_metrics(metrics: Mapping[str, Any] | None, ctx: str) -> None:
    if metrics is None:
        return
    _req_map(metrics, ctx)
    for key in ("prompt_token_ids", "completion_token_ids"):
        vals = metrics.get(key)
        if vals is not None:
            seq = _req_list(vals, f"{ctx}.{key}")
            for tok in seq:
                _chk(
                    isinstance(tok, int) and not isinstance(tok, bool) and 0 <= tok <= _U32_MAX,
                    f"{ctx}.{key}: invalid token id {tok!r}",
                )
    lp = metrics.get("logprobs")
    if lp is not None:
        lp_seq = _req_list(lp, f"{ctx}.logprobs")
        for val in lp_seq:
            _chk(
                isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)),
                f"{ctx}.logprobs: invalid logprob {val!r}",
            )
        comp = metrics.get("completion_token_ids")
        if comp is not None:
            _chk(len(lp_seq) == len(comp), f"{ctx}: logprobs length mismatch")


@dataclass
class AtifV2Meta:
    schema_version: str = ATIF_V2_SCHEMA_VERSION
    document_type: str = "trajectories"
    create_time: str | None = None
    manifest: dict[str, Any] | None = None
    extensions: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    _KNOWN = frozenset({"schema_version", "document_type", "create_time", "manifest", "extensions"})

    @classmethod
    def from_dict(cls, data: Any) -> AtifV2Meta:
        m = _req_map(data, "AtifV2Meta")
        schema_version = _req_str(m.get("schema_version"), "AtifV2Meta.schema_version")
        doc_type = _req_str(m.get("document_type"), "AtifV2Meta.document_type")
        obj = cls(
            schema_version=schema_version,
            document_type=doc_type,
            create_time=_opt_str(m.get("create_time"), "AtifV2Meta.create_time"),
            manifest=_opt_map(m.get("manifest"), "AtifV2Meta.manifest"),
            extensions=_opt_map(m.get("extensions"), "AtifV2Meta.extensions") or {},
            extra=_extra_fields(m, cls._KNOWN),
        )
        obj.validate()
        return obj

    def validate(self) -> None:
        _chk(
            self.schema_version == ATIF_V2_SCHEMA_VERSION,
            f"unsupported ATIF v2 schema_version: {self.schema_version!r}",
        )
        _chk(
            self.document_type in ATIF_V2_DOCUMENT_TYPES,
            f"unsupported ATIF v2 document_type: {self.document_type!r}",
        )
        if self.create_time is not None:
            _timestamp_ms(self.create_time)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"schema_version": self.schema_version, "document_type": self.document_type}
        if self.create_time is not None:
            out["create_time"] = self.create_time
        if self.manifest is not None:
            out["manifest"] = copy.deepcopy(self.manifest)
        if self.extensions:
            out["extensions"] = copy.deepcopy(self.extensions)
        for k, v in self.extra.items():
            out[k] = copy.deepcopy(v)
        return out


@dataclass
class AtifV2MediaSource:
    media_type: str = "application/octet-stream"
    uri: str = ""
    digest: str | None = None
    size_bytes: int | None = None
    duration_sec: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    _KNOWN = frozenset({"media_type", "uri", "path", "digest", "sha256", "size_bytes", "duration_sec"})

    @classmethod
    def from_dict(cls, data: Any) -> AtifV2MediaSource:
        m = _req_map(data, "AtifV2MediaSource")
        uri = _alias(m, "uri", "path", "AtifV2MediaSource")
        digest = _alias(m, "digest", "sha256", "AtifV2MediaSource")
        media_type = _opt_str(m.get("media_type"), "AtifV2MediaSource.media_type") or "application/octet-stream"
        size_bytes = _opt_int(m.get("size_bytes"), "AtifV2MediaSource.size_bytes")
        _chk(size_bytes is None or size_bytes >= 0, "AtifV2MediaSource.size_bytes must be >= 0")
        duration = _opt_float(m.get("duration_sec"), "AtifV2MediaSource.duration_sec")
        obj = cls(
            media_type=media_type,
            uri=_opt_str(uri, "AtifV2MediaSource.uri") or "",
            digest=_opt_str(digest, "AtifV2MediaSource.digest"),
            size_bytes=size_bytes,
            duration_sec=duration,
            extra=_extra_fields(m, cls._KNOWN),
        )
        return obj

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"media_type": self.media_type}
        if self.uri:
            out["uri"] = self.uri
        if self.digest is not None:
            out["digest"] = self.digest
        if self.size_bytes is not None:
            out["size_bytes"] = self.size_bytes
        if self.duration_sec is not None:
            out["duration_sec"] = self.duration_sec
        for k, v in self.extra.items():
            out[k] = copy.deepcopy(v)
        return out


@dataclass
class AtifV2Reasoning:
    text: str
    summarized: bool | None = None
    signature: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    _KNOWN = frozenset({"text", "summarized", "signature"})

    @classmethod
    def from_dict(cls, data: Any) -> AtifV2Reasoning:
        if isinstance(data, str):
            return cls(text=data)
        m = _req_map(data, "AtifV2Reasoning")
        return cls(
            text=_req_str(m.get("text"), "AtifV2Reasoning.text"),
            summarized=_opt_bool(m.get("summarized"), "AtifV2Reasoning.summarized"),
            signature=_opt_str(m.get("signature"), "AtifV2Reasoning.signature"),
            extra=_extra_fields(m, cls._KNOWN),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"text": self.text}
        if self.summarized is not None:
            out["summarized"] = self.summarized
        if self.signature is not None:
            out["signature"] = self.signature
        for k, v in self.extra.items():
            out[k] = copy.deepcopy(v)
        return out


@dataclass
class AtifV2ContentPart:
    type: str = "text"
    text: str | None = None
    reasoning: AtifV2Reasoning | None = None
    data: Any = None
    source: AtifV2MediaSource | None = None
    action_id: str | None = None
    truncated_fields: list[str] = field(default_factory=list)
    extensions: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    _KNOWN = frozenset(
        {
            "type",
            "text",
            "reasoning",
            "thinking",
            "data",
            "source",
            "blob",
            "action_id",
            "truncated_fields",
            "extensions",
        }
    )

    @classmethod
    def from_dict(cls, data: Any) -> AtifV2ContentPart:
        if isinstance(data, str):
            return cls(type="text", text=data)
        m = _req_map(data, "AtifV2ContentPart")
        part_type = _opt_str(m.get("type"), "AtifV2ContentPart.type")
        raw_reasoning = _alias(m, "reasoning", "thinking", "AtifV2ContentPart")
        reasoning = None
        text = _opt_str(m.get("text"), "AtifV2ContentPart.text")
        if raw_reasoning is not None:
            reasoning = AtifV2Reasoning.from_dict(raw_reasoning)
        elif part_type in ("reasoning", "thinking") and text is not None:
            reasoning = AtifV2Reasoning(text=text)
            text = None
        raw_src = _alias(m, "source", "blob", "AtifV2ContentPart")
        source = AtifV2MediaSource.from_dict(raw_src) if raw_src is not None else None
        action_id = _opt_str(m.get("action_id"), "AtifV2ContentPart.action_id")
        if part_type is None:
            if reasoning is not None:
                part_type = "reasoning"
            elif action_id is not None:
                part_type = "action"
            elif source is not None:
                part_type = "blob"
            elif "data" in m and m["data"] is not None:
                part_type = "data"
            else:
                part_type = "text"
        trunc = [
            _req_str(x, "AtifV2ContentPart.truncated_fields")
            for x in _req_list(m.get("truncated_fields") or [], "AtifV2ContentPart.truncated_fields")
        ]
        return cls(
            type=part_type,
            text=text,
            reasoning=reasoning,
            data=copy.deepcopy(m["data"]) if "data" in m else None,
            source=source,
            action_id=action_id,
            truncated_fields=trunc,
            extensions=_opt_map(m.get("extensions"), "AtifV2ContentPart.extensions") or {},
            extra=_extra_fields(m, cls._KNOWN),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"type": self.type}
        if self.text is not None:
            out["text"] = self.text
        if self.reasoning is not None:
            out["reasoning"] = self.reasoning.to_dict()
        if self.data is not None:
            out["data"] = copy.deepcopy(self.data)
        if self.source is not None:
            out["source"] = self.source.to_dict()
        if self.action_id is not None:
            out["action_id"] = self.action_id
        if self.truncated_fields:
            out["truncated_fields"] = list(self.truncated_fields)
        if self.extensions:
            out["extensions"] = copy.deepcopy(self.extensions)
        for k, v in self.extra.items():
            out[k] = copy.deepcopy(v)
        return out


@dataclass
class AtifV2Action:
    action_id: str
    name: str
    arguments: Any = field(default_factory=dict)
    output: list[AtifV2ContentPart] = field(default_factory=list)
    executor: str = "client"
    type: str | None = None
    status: str | None = None
    errored: bool = False
    error: Any = None
    canonical: dict[str, Any] | None = None
    parent_action_id: str | None = None
    task_id: str | None = None
    task_detached: bool | None = None
    environment_name: str | None = None
    approval: dict[str, Any] | None = None
    model: dict[str, Any] | None = None
    metrics: dict[str, Any] | None = None
    start_time: str | None = None
    end_time: str | None = None
    subagent_trajectory_id: str | None = None
    truncated_fields: list[str] = field(default_factory=list)
    extensions: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    _KNOWN = frozenset(
        {
            "action_id",
            "tool_call_id",
            "id",
            "name",
            "function_name",
            "arguments",
            "inputs",
            "input",
            "output",
            "outputs",
            "observations",
            "observation",
            "executor",
            "type",
            "status",
            "errored",
            "error",
            "canonical",
            "canonical_action",
            "parent_action_id",
            "task_id",
            "task_detached",
            "environment_name",
            "approval",
            "model",
            "metrics",
            "start_time",
            "end_time",
            "subagent_trajectory_id",
            "truncated_fields",
            "extensions",
        }
    )

    @property
    def canonical_action(self) -> dict[str, Any] | None:
        return self.canonical

    @property
    def is_error(self) -> bool:
        return bool(
            self.errored or self.error is not None or (self.status or "").lower() in ("error", "failed", "failure")
        )

    @classmethod
    def from_dict(cls, data: Any) -> AtifV2Action:
        m = _req_map(data, "AtifV2Action")
        raw_id = _alias(m, "action_id", "tool_call_id", "AtifV2Action")
        if raw_id is None:
            raw_id = m.get("id")
        action_id = _req_str(raw_id, "AtifV2Action.action_id")
        name = _req_str(_alias(m, "name", "function_name", "AtifV2Action"), "AtifV2Action.name")
        raw_args = _alias(m, "arguments", "inputs", "AtifV2Action")
        if raw_args is None and "input" in m:
            raw_args = m["input"]
        arguments = copy.deepcopy(raw_args) if raw_args is not None else {}
        raw_out = _alias(m, "output", "outputs", "AtifV2Action")
        if raw_out is None:
            raw_out = _alias(m, "observations", "observation", "AtifV2Action")
        output = _parse_v2_content_list(raw_out, "AtifV2Action.output")
        executor = _opt_str(m.get("executor"), "AtifV2Action.executor") or "client"
        canonical = _opt_map(_alias(m, "canonical", "canonical_action", "AtifV2Action"), "AtifV2Action.canonical")
        errored = _opt_bool(m.get("errored"), "AtifV2Action.errored")
        error = copy.deepcopy(m.get("error")) if "error" in m else None
        status = _opt_str(m.get("status"), "AtifV2Action.status")
        is_err = (
            bool(errored)
            if errored is not None
            else (error is not None or (status or "").lower() in ("error", "failed", "failure"))
        )
        sub_id = _opt_str(m.get("subagent_trajectory_id"), "AtifV2Action.subagent_trajectory_id")
        if sub_id is None and isinstance(canonical, Mapping):
            sub_id = _opt_str(canonical.get("subagent_trajectory_id"), "AtifV2Action.canonical.subagent_trajectory_id")
        trunc = [
            _req_str(x, "AtifV2Action.truncated_fields")
            for x in _req_list(m.get("truncated_fields") or [], "AtifV2Action.truncated_fields")
        ]
        obj = cls(
            action_id=action_id,
            name=name,
            arguments=arguments,
            output=output,
            executor=executor,
            type=_opt_str(m.get("type"), "AtifV2Action.type"),
            status=status,
            errored=is_err,
            error=error,
            canonical=canonical,
            parent_action_id=_opt_str(m.get("parent_action_id"), "AtifV2Action.parent_action_id"),
            task_id=_opt_str(m.get("task_id"), "AtifV2Action.task_id"),
            task_detached=_opt_bool(m.get("task_detached"), "AtifV2Action.task_detached"),
            environment_name=_opt_str(m.get("environment_name"), "AtifV2Action.environment_name"),
            approval=_opt_map(m.get("approval"), "AtifV2Action.approval"),
            model=_opt_map(m.get("model"), "AtifV2Action.model"),
            metrics=_opt_map(m.get("metrics"), "AtifV2Action.metrics"),
            start_time=_opt_str(m.get("start_time"), "AtifV2Action.start_time"),
            end_time=_opt_str(m.get("end_time"), "AtifV2Action.end_time"),
            subagent_trajectory_id=sub_id,
            truncated_fields=trunc,
            extensions=_opt_map(m.get("extensions"), "AtifV2Action.extensions") or {},
            extra=_extra_fields(m, cls._KNOWN),
        )
        obj.validate()
        return obj

    def validate(self) -> None:
        _chk(bool(self.action_id) and bool(self.name), "invalid ATIF v2 action: action_id and name required")
        _chk(self.executor in ATIF_V2_EXECUTORS, f"invalid ATIF v2 action executor: {self.executor!r}")
        if self.start_time is not None:
            _timestamp_ms(self.start_time)
        if self.end_time is not None:
            _timestamp_ms(self.end_time)
        _validate_metrics(self.metrics, "AtifV2Action.metrics")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "action_id": self.action_id,
            "name": self.name,
            "arguments": copy.deepcopy(self.arguments),
            "executor": self.executor,
            "output": [p.to_dict() for p in self.output],
        }
        if self.type is not None:
            out["type"] = self.type
        if self.status is not None:
            out["status"] = self.status
        if self.errored:
            out["errored"] = True
        if self.error is not None:
            out["error"] = copy.deepcopy(self.error)
        if self.canonical is not None:
            out["canonical"] = copy.deepcopy(self.canonical)
        for key in (
            "parent_action_id",
            "task_id",
            "task_detached",
            "environment_name",
            "start_time",
            "end_time",
            "subagent_trajectory_id",
        ):
            val = getattr(self, key)
            if val is not None:
                out[key] = val
        for key in ("approval", "model", "metrics"):
            val = getattr(self, key)
            if val is not None:
                out[key] = copy.deepcopy(val)
        if self.truncated_fields:
            out["truncated_fields"] = list(self.truncated_fields)
        if self.extensions:
            out["extensions"] = copy.deepcopy(self.extensions)
        for k, v in self.extra.items():
            out[k] = copy.deepcopy(v)
        return out


@dataclass
class AtifV2Compaction:
    trigger: str | None = None
    boundary: str | None = None
    event_id_start: str | None = None
    event_id_end: str | None = None
    step_id_start: int | None = None
    step_id_end: int | None = None
    summary: str | None = None
    tokens_before: int | None = None
    tokens_after: int | None = None
    compaction_trajectory_id: str | None = None
    extensions: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    _KNOWN = frozenset(
        {
            "trigger",
            "boundary",
            "event_id_start",
            "event_id_end",
            "step_id_start",
            "step_id_end",
            "summary",
            "tokens_before",
            "tokens_after",
            "compaction_trajectory_id",
            "extensions",
        }
    )

    @classmethod
    def from_dict(cls, data: Any) -> AtifV2Compaction:
        m = _req_map(data, "AtifV2Compaction")
        obj = cls(
            trigger=_opt_str(m.get("trigger"), "AtifV2Compaction.trigger"),
            boundary=_opt_str(m.get("boundary"), "AtifV2Compaction.boundary"),
            event_id_start=_opt_str(m.get("event_id_start"), "AtifV2Compaction.event_id_start"),
            event_id_end=_opt_str(m.get("event_id_end"), "AtifV2Compaction.event_id_end"),
            step_id_start=_opt_int(m.get("step_id_start"), "AtifV2Compaction.step_id_start"),
            step_id_end=_opt_int(m.get("step_id_end"), "AtifV2Compaction.step_id_end"),
            summary=_opt_str(m.get("summary"), "AtifV2Compaction.summary"),
            tokens_before=_opt_int(m.get("tokens_before"), "AtifV2Compaction.tokens_before"),
            tokens_after=_opt_int(m.get("tokens_after"), "AtifV2Compaction.tokens_after"),
            compaction_trajectory_id=_opt_str(
                m.get("compaction_trajectory_id"), "AtifV2Compaction.compaction_trajectory_id"
            ),
            extensions=_opt_map(m.get("extensions"), "AtifV2Compaction.extensions") or {},
            extra=_extra_fields(m, cls._KNOWN),
        )
        obj.validate()
        return obj

    def validate(self) -> None:
        if self.boundary is not None:
            _chk(
                self.boundary in ATIF_V2_COMPACTION_BOUNDARIES,
                f"invalid ATIF v2 compaction boundary: {self.boundary!r}",
            )
        if self.step_id_start is not None:
            _chk(1 <= self.step_id_start <= _U32_MAX, f"invalid compaction step_id_start: {self.step_id_start!r}")
        if self.step_id_end is not None:
            _chk(1 <= self.step_id_end <= _U32_MAX, f"invalid compaction step_id_end: {self.step_id_end!r}")
        if self.step_id_start is not None and self.step_id_end is not None:
            _chk(self.step_id_start <= self.step_id_end, "compaction step_id_start > step_id_end")
        if self.tokens_before is not None:
            _chk(self.tokens_before >= 0, "compaction tokens_before must be >= 0")
        if self.tokens_after is not None:
            _chk(self.tokens_after >= 0, "compaction tokens_after must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key in (
            "trigger",
            "boundary",
            "event_id_start",
            "event_id_end",
            "step_id_start",
            "step_id_end",
            "summary",
            "tokens_before",
            "tokens_after",
            "compaction_trajectory_id",
        ):
            val = getattr(self, key)
            if val is not None:
                out[key] = val
        if self.extensions:
            out["extensions"] = copy.deepcopy(self.extensions)
        for k, v in self.extra.items():
            out[k] = copy.deepcopy(v)
        return out


def _parse_v2_content_list(value: Any, ctx: str) -> list[AtifV2ContentPart]:
    if value is None:
        return []
    if isinstance(value, str):
        return [AtifV2ContentPart(type="text", text=value)] if value else []
    if isinstance(value, Mapping):
        if "type" in value or "text" in value or "reasoning" in value or "source" in value or "action_id" in value:
            return [AtifV2ContentPart.from_dict(value)]
        return [AtifV2ContentPart(type="data", data=copy.deepcopy(dict(value)))]
    items = _req_list(value, ctx)
    return [AtifV2ContentPart.from_dict(item) for item in items]


def _resolve_blob_bytes(
    ref: str | Mapping[str, Any] | AtifV2MediaSource, blobs: Mapping[str, bytes] | None
) -> bytes | None:
    if not blobs:
        return None
    digest: str | None = None
    if isinstance(ref, AtifV2MediaSource):
        if ref.digest:
            digest = _parse_sha256_hex(ref.digest, "blob digest")
        elif ref.uri:
            digest = _blob_path_sha256(ref.uri)
    elif isinstance(ref, Mapping):
        raw_d = ref.get("digest") or ref.get("sha256")
        if isinstance(raw_d, str):
            digest = _parse_sha256_hex(raw_d, "blob digest")
        elif isinstance(ref.get("uri"), str):
            digest = _blob_path_sha256(ref["uri"])
    elif isinstance(ref, str):
        digest = _blob_path_sha256(ref) or _parse_sha256_hex(ref, "blob reference")
    return blobs.get(digest) if digest is not None else None


def atif_v2_content_to_plain_text(
    parts: Sequence[AtifV2ContentPart],
    *,
    blobs: Mapping[str, bytes] | None = None,
    include_reasoning: bool = False,
) -> str:
    """Flatten ATIF v2.0 content parts to plain text, optionally resolving text/JSON blobs."""
    lines: list[str] = []
    for part in parts:
        if part.type in ("reasoning", "thinking") or part.reasoning is not None:
            if include_reasoning and part.reasoning is not None:
                lines.append(part.reasoning.text)
            continue
        if part.type == "action":
            continue
        if part.text is not None:
            lines.append(part.text)
        elif part.source is not None:
            blob_bytes = _resolve_blob_bytes(part.source, blobs)
            if blob_bytes is not None and (
                part.source.media_type.startswith("text/") or part.source.media_type == "application/json"
            ):
                lines.append(blob_bytes.decode("utf-8", errors="replace"))
            else:
                loc = part.source.uri or part.source.digest or ""
                lines.append(f"[{part.type}:{part.source.media_type}:{loc}]")
        elif part.data is not None:
            lines.append(json.dumps(part.data, separators=(",", ":"), ensure_ascii=False))
        else:
            lines.append(json.dumps(part.to_dict(), separators=(",", ":"), ensure_ascii=False))
    return "\n".join(lines)


@dataclass
class AtifV2Step:
    step_id: int
    source: AtifSource
    trajectory_id: str | None = None
    session_id: str | None = None
    content: list[AtifV2ContentPart] = field(default_factory=list)
    actions: list[AtifV2Action] = field(default_factory=list)
    compaction: AtifV2Compaction | None = None
    timestamp: str | None = None
    start_time: str | None = None
    end_time: str | None = None
    model_name: str | None = None
    model: dict[str, Any] | None = None
    metrics: dict[str, Any] | None = None
    stop_reason: str | None = None
    is_copied_context: bool | None = None
    reasoning_effort: Any = None
    event_ids: list[str] = field(default_factory=list)
    extensions: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    _KNOWN = frozenset(
        {
            "step_id",
            "source",
            "role",
            "trajectory_id",
            "session_id",
            "content",
            "message",
            "reasoning_content",
            "actions",
            "compaction",
            "timestamp",
            "start_time",
            "end_time",
            "model_name",
            "model",
            "metrics",
            "stop_reason",
            "is_copied_context",
            "copied_context",
            "reasoning_effort",
            "event_ids",
            "extensions",
        }
    )

    @classmethod
    def from_dict(cls, data: Any, *, default_step_id: int | None = None) -> AtifV2Step:
        m = _req_map(data, "AtifV2Step")
        raw_step_id = m.get("step_id")
        if raw_step_id is None and default_step_id is not None:
            step_id = default_step_id
        else:
            step_id = _req_int(raw_step_id, "AtifV2Step.step_id")
        source = _parse_v2_source(m, "AtifV2Step")
        content = _parse_v2_content_list(m.get("content"), "AtifV2Step.content")
        if not content and m.get("message") is not None:
            content = _parse_v2_content_list(m.get("message"), "AtifV2Step.message")
        rc = _opt_str(m.get("reasoning_content"), "AtifV2Step.reasoning_content")
        if rc is not None and not any(p.reasoning is not None for p in content):
            content.insert(0, AtifV2ContentPart(type="reasoning", reasoning=AtifV2Reasoning(text=rc)))
        actions = [AtifV2Action.from_dict(a) for a in _req_list(m.get("actions") or [], "AtifV2Step.actions")]
        raw_comp = m.get("compaction")
        compaction = AtifV2Compaction.from_dict(raw_comp) if raw_comp is not None else None
        model = _opt_map(m.get("model"), "AtifV2Step.model")
        model_name = _opt_str(m.get("model_name"), "AtifV2Step.model_name")
        if model_name is None and isinstance(model, Mapping):
            model_name = _opt_str(model.get("name"), "AtifV2Step.model.name")
        copied = _alias(m, "is_copied_context", "copied_context", "AtifV2Step")
        event_ids = [
            _req_str(x, "AtifV2Step.event_ids") for x in _req_list(m.get("event_ids") or [], "AtifV2Step.event_ids")
        ]
        obj = cls(
            step_id=step_id,
            source=source,
            trajectory_id=_opt_str(m.get("trajectory_id"), "AtifV2Step.trajectory_id"),
            session_id=_opt_str(m.get("session_id"), "AtifV2Step.session_id"),
            content=content,
            actions=actions,
            compaction=compaction,
            timestamp=_opt_str(m.get("timestamp"), "AtifV2Step.timestamp"),
            start_time=_opt_str(m.get("start_time"), "AtifV2Step.start_time"),
            end_time=_opt_str(m.get("end_time"), "AtifV2Step.end_time"),
            model_name=model_name,
            model=model,
            metrics=_opt_map(m.get("metrics"), "AtifV2Step.metrics"),
            stop_reason=_opt_str(m.get("stop_reason"), "AtifV2Step.stop_reason"),
            is_copied_context=_opt_bool(copied, "AtifV2Step.is_copied_context"),
            reasoning_effort=copy.deepcopy(m.get("reasoning_effort")) if "reasoning_effort" in m else None,
            event_ids=event_ids,
            extensions=_opt_map(m.get("extensions"), "AtifV2Step.extensions") or {},
            extra=_extra_fields(m, cls._KNOWN),
        )
        return obj

    def effective_timestamp(self) -> str | None:
        return self.timestamp or self.start_time or self.end_time

    def reasoning_text(self) -> str:
        return "\n".join(p.reasoning.text for p in self.content if p.reasoning is not None)

    def plain_text(self, *, blobs: Mapping[str, bytes] | None = None) -> str:
        return atif_v2_content_to_plain_text(self.content, blobs=blobs, include_reasoning=False)

    def validate(self) -> None:
        _chk(
            isinstance(self.step_id, int) and not isinstance(self.step_id, bool) and 1 <= self.step_id <= _U32_MAX,
            f"invalid ATIF v2 step_id: {self.step_id!r}",
        )
        for ts in (self.timestamp, self.start_time, self.end_time):
            if ts is not None:
                _timestamp_ms(ts)
        for action in self.actions:
            action.validate()
        if self.compaction is not None:
            self.compaction.validate()
        _validate_metrics(self.metrics, "AtifV2Step.metrics")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "step_id": self.step_id,
            "source": self.source.value,
            "content": [p.to_dict() for p in self.content],
        }
        if self.trajectory_id is not None:
            out["trajectory_id"] = self.trajectory_id
        if self.session_id is not None:
            out["session_id"] = self.session_id
        if self.actions:
            out["actions"] = [a.to_dict() for a in self.actions]
        if self.compaction is not None:
            out["compaction"] = self.compaction.to_dict()
        for key in ("timestamp", "start_time", "end_time", "model_name", "stop_reason", "is_copied_context"):
            val = getattr(self, key)
            if val is not None:
                out[key] = val
        for key in ("model", "metrics"):
            val = getattr(self, key)
            if val is not None:
                out[key] = copy.deepcopy(val)
        if self.reasoning_effort is not None:
            out["reasoning_effort"] = copy.deepcopy(self.reasoning_effort)
        if self.event_ids:
            out["event_ids"] = list(self.event_ids)
        if self.extensions:
            out["extensions"] = copy.deepcopy(self.extensions)
        for k, v in self.extra.items():
            out[k] = copy.deepcopy(v)
        return out


def _parse_v2_agent(data: Any) -> tuple[AtifAgent, dict[str, Any]]:
    m = _req_map(data, "AtifV2Trajectory.agent")
    name = _req_str(m.get("name"), "AtifV2Trajectory.agent.name")
    version = _opt_str(m.get("version"), "AtifV2Trajectory.agent.version") or ""
    model = _opt_map(m.get("model"), "AtifV2Trajectory.agent.model")
    model_name = _opt_str(m.get("model_name"), "AtifV2Trajectory.agent.model_name")
    if model_name is None and isinstance(model, Mapping):
        model_name = _opt_str(model.get("name"), "AtifV2Trajectory.agent.model.name")
    extra = {k: copy.deepcopy(v) for k, v in m.items() if k not in ("name", "version", "model_name")}
    return AtifAgent(name=name, version=version, model_name=model_name), extra


def _agent_to_v2_dict(agent: AtifAgent, agent_extra: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"name": agent.name}
    if agent.version:
        out["version"] = agent.version
    if agent.model_name is not None:
        out["model_name"] = agent.model_name
    for k, v in agent_extra.items():
        out[k] = copy.deepcopy(v)
    return out


@dataclass
class AtifV2Trajectory:
    trajectory_id: str
    agent: AtifAgent
    session_id: str | None = None
    steps: list[AtifV2Step] = field(default_factory=list)
    schema_version: str = ATIF_V2_SCHEMA_VERSION
    parent_trajectory_id: str | None = None
    parent_reason: str | None = None
    parent_event_id: str | None = None
    parent_action_id: str | None = None
    parent_step_id: int | None = None
    parent_steps_excluded: bool = False
    ancestor_trajectory_ids: list[str] = field(default_factory=list)
    child_trajectory_ids: list[str] = field(default_factory=list)
    trajectory_depth: int | None = None
    environments: list[dict[str, Any]] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    notes: str | None = None
    status: str | None = None
    reward: float | None = None
    final_metrics: dict[str, Any] | None = None
    agent_extra: dict[str, Any] = field(default_factory=dict)
    extensions: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    _KNOWN = frozenset(
        {
            "trajectory_id",
            "session_id",
            "agent",
            "steps",
            "schema_version",
            "parent_trajectory_id",
            "parent_reason",
            "parent_event_id",
            "parent_action_id",
            "parent_step_id",
            "parent_steps_excluded",
            "ancestor_trajectory_ids",
            "child_trajectory_ids",
            "trajectory_depth",
            "environments",
            "tags",
            "notes",
            "status",
            "reward",
            "final_metrics",
            "extensions",
        }
    )

    @classmethod
    def from_dict(cls, data: Any) -> AtifV2Trajectory:
        m = _req_map(data, "AtifV2Trajectory")
        _chk(m.get("agent") is not None, "AtifV2Trajectory.agent: required field missing")
        agent, agent_extra = _parse_v2_agent(m["agent"])
        session_id = _opt_str(m.get("session_id"), "AtifV2Trajectory.session_id")
        trajectory_id = _opt_str(m.get("trajectory_id"), "AtifV2Trajectory.trajectory_id") or session_id
        _chk(bool(trajectory_id), "AtifV2Trajectory: trajectory_id or session_id required")
        version = _opt_str(m.get("schema_version"), "AtifV2Trajectory.schema_version") or ATIF_V2_SCHEMA_VERSION
        steps = [AtifV2Step.from_dict(s) for s in _req_list(m.get("steps") or [], "AtifV2Trajectory.steps")]
        extensions = _opt_map(m.get("extensions"), "AtifV2Trajectory.extensions") or {}
        extra = _extra_fields(m, cls._KNOWN)
        reward = _extract_v2_reward(m, extensions, extra)
        envs = [
            dict(_req_map(e, "AtifV2Trajectory.environments"))
            for e in _req_list(m.get("environments") or [], "AtifV2Trajectory.environments")
        ]
        tags = [_req_str(t, "AtifV2Trajectory.tags") for t in _req_list(m.get("tags") or [], "AtifV2Trajectory.tags")]
        anc = [
            _req_str(x, "AtifV2Trajectory.ancestor_trajectory_ids")
            for x in _req_list(m.get("ancestor_trajectory_ids") or [], "AtifV2Trajectory.ancestor_trajectory_ids")
        ]
        chd = [
            _req_str(x, "AtifV2Trajectory.child_trajectory_ids")
            for x in _req_list(m.get("child_trajectory_ids") or [], "AtifV2Trajectory.child_trajectory_ids")
        ]
        return cls(
            trajectory_id=trajectory_id or "",
            agent=agent,
            session_id=session_id,
            steps=steps,
            schema_version=version,
            parent_trajectory_id=_opt_str(m.get("parent_trajectory_id"), "AtifV2Trajectory.parent_trajectory_id"),
            parent_reason=_opt_str(m.get("parent_reason"), "AtifV2Trajectory.parent_reason"),
            parent_event_id=_opt_str(m.get("parent_event_id"), "AtifV2Trajectory.parent_event_id"),
            parent_action_id=_opt_str(m.get("parent_action_id"), "AtifV2Trajectory.parent_action_id"),
            parent_step_id=_opt_int(m.get("parent_step_id"), "AtifV2Trajectory.parent_step_id"),
            parent_steps_excluded=bool(
                _opt_bool(m.get("parent_steps_excluded"), "AtifV2Trajectory.parent_steps_excluded")
            ),
            ancestor_trajectory_ids=anc,
            child_trajectory_ids=chd,
            trajectory_depth=_opt_int(m.get("trajectory_depth"), "AtifV2Trajectory.trajectory_depth"),
            environments=copy.deepcopy(envs),
            tags=tags,
            notes=_opt_str(m.get("notes"), "AtifV2Trajectory.notes"),
            status=_opt_str(m.get("status"), "AtifV2Trajectory.status"),
            reward=reward,
            final_metrics=_opt_map(m.get("final_metrics"), "AtifV2Trajectory.final_metrics"),
            agent_extra=agent_extra,
            extensions=extensions,
            extra=extra,
        )

    def validate(self) -> None:
        _chk(
            self.schema_version == ATIF_V2_SCHEMA_VERSION,
            f"unsupported ATIF v2 schema_version: {self.schema_version!r}",
        )
        _chk(bool(self.trajectory_id), "ATIF v2 trajectory_id required")
        _chk(bool(self.agent.name), "ATIF v2 agent.name required")
        _chk(self.reward is None or math.isfinite(self.reward), f"non-finite ATIF v2 reward: {self.reward!r}")
        prev_id = 0
        for idx, step in enumerate(self.steps):
            step.validate()
            if self.parent_steps_excluded:
                _chk(step.step_id > prev_id, f"ATIF v2 delta steps must increase; got {step.step_id} after {prev_id}")
            else:
                _chk(step.step_id == idx + 1, f"ATIF v2 steps must be contiguous 1-based; expected {idx + 1}")
            prev_id = step.step_id

    def to_dict(self, *, include_steps: bool = True) -> dict[str, Any]:
        out: dict[str, Any] = {
            "trajectory_id": self.trajectory_id,
            "agent": _agent_to_v2_dict(self.agent, self.agent_extra),
        }
        if include_steps:
            out["schema_version"] = self.schema_version
        if self.session_id is not None:
            out["session_id"] = self.session_id
        for key in (
            "parent_trajectory_id",
            "parent_reason",
            "parent_event_id",
            "parent_action_id",
            "parent_step_id",
            "trajectory_depth",
            "notes",
            "status",
            "reward",
        ):
            val = getattr(self, key)
            if val is not None:
                out[key] = val
        if self.parent_steps_excluded:
            out["parent_steps_excluded"] = True
        for key in ("ancestor_trajectory_ids", "child_trajectory_ids", "environments", "tags"):
            val = getattr(self, key)
            if val:
                out[key] = copy.deepcopy(val)
        if self.final_metrics is not None:
            out["final_metrics"] = copy.deepcopy(self.final_metrics)
        if self.extensions:
            out["extensions"] = copy.deepcopy(self.extensions)
        for k, v in self.extra.items():
            out[k] = copy.deepcopy(v)
        if include_steps:
            out["steps"] = [s.to_dict() for s in self.steps]
        return out


def _extract_v2_reward(m: Mapping[str, Any], extensions: Mapping[str, Any], extra: Mapping[str, Any]) -> float | None:
    if m.get("reward") is not None:
        return _opt_float(m.get("reward"), "AtifV2Trajectory.reward")
    fm = m.get("final_metrics")
    if isinstance(fm, Mapping) and fm.get("reward") is not None:
        return _opt_float(fm.get("reward"), "AtifV2Trajectory.final_metrics.reward")
    raw_extra = extra.get("extra")
    if isinstance(raw_extra, Mapping) and raw_extra.get("reward") is not None:
        return _opt_float(raw_extra.get("reward"), "AtifV2Trajectory.extra.reward")
    v1_ext = extensions.get(ATIF_V1_COMPAT_EXT)
    if isinstance(v1_ext, Mapping):
        v1_extra = v1_ext.get("extra")
        if isinstance(v1_extra, Mapping) and v1_extra.get("reward") is not None:
            return _opt_float(v1_extra.get("reward"), "AtifV2Trajectory.extensions.v1.extra.reward")
    return None


@dataclass
class AtifV2Document:
    meta: AtifV2Meta
    trajectories: list[AtifV2Trajectory] = field(default_factory=list)
    sessions: dict[str, dict[str, Any]] = field(default_factory=dict)
    records: list[dict[str, Any]] = field(default_factory=list)
    blobs: dict[str, bytes] = field(default_factory=dict)
    extensions: list[dict[str, Any]] = field(default_factory=list)

    def validate(self) -> None:
        self.meta.validate()
        for traj in self.trajectories:
            traj.validate()

    def resolve_blob(self, ref: str | Mapping[str, Any] | AtifV2MediaSource) -> bytes:
        data = _resolve_blob_bytes(ref, self.blobs)
        if data is None:
            raise InvalidInputError(f"ATIF blob not found: {ref!r}")
        return data

    def resolve_blob_text(self, ref: str | Mapping[str, Any] | AtifV2MediaSource, *, encoding: str = "utf-8") -> str:
        return self.resolve_blob(ref).decode(encoding)

    def to_records(self, *, document_type: str | None = None, preserve_raw: bool = False) -> list[dict[str, Any]]:
        if preserve_raw and self.records:
            return copy.deepcopy(self.records)
        doc_type = document_type or self.meta.document_type
        _chk(doc_type in ATIF_V2_DOCUMENT_TYPES, f"unsupported ATIF v2 document_type: {doc_type!r}")
        meta = copy.deepcopy(self.meta)
        meta.document_type = doc_type
        out: list[dict[str, Any]] = [{"type": "meta", "meta": meta.to_dict()}]
        for sid, sess in self.sessions.items():
            payload = copy.deepcopy(sess)
            payload.setdefault("session_id", sid)
            out.append({"type": "session", "session_id": sid, "session": payload})
        for traj in self.trajectories:
            t_dict = traj.to_dict(include_steps=False)
            rec: dict[str, Any] = {"type": "trajectory", "trajectory_id": traj.trajectory_id, "trajectory": t_dict}
            if traj.session_id is not None:
                rec["session_id"] = traj.session_id
            out.append(rec)
            for step in traj.steps:
                s_dict = step.to_dict()
                s_dict.setdefault("trajectory_id", traj.trajectory_id)
                s_rec: dict[str, Any] = {"type": "step", "trajectory_id": traj.trajectory_id, "step": s_dict}
                if traj.session_id is not None:
                    s_rec["session_id"] = traj.session_id
                out.append(s_rec)
        for ext in self.extensions:
            out.append(copy.deepcopy(ext))
        return out

    def to_jsonl(self, *, document_type: str | None = None, preserve_raw: bool = False) -> str:
        recs = self.to_records(document_type=document_type, preserve_raw=preserve_raw)
        return "\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":"), allow_nan=False) for r in recs) + "\n"

    def to_tar_bytes(
        self,
        *,
        compress: bool = False,
        compression_level: int = 3,
        archive_name: str | None = None,
        sharded_blobs: bool = True,
    ) -> bytes:
        return write_atif_v2_archive(
            self,
            compress=compress,
            compression_level=compression_level,
            archive_name=archive_name,
            sharded_blobs=sharded_blobs,
        )


def _zstd_decompress(data: bytes, max_out_len: int) -> bytes:
    for mod_name in ("compression.zstd", "zstandard"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if mod_name == "compression.zstd":
            out = mod.decompress(data)
        else:
            out = mod.ZstdDecompressor().decompress(data, max_output_size=max_out_len)
        _chk(len(out) <= max_out_len, "ATIF zstd archive exceeds max_archive_bytes")
        return bytes(out)
    raise InvalidInputError("zstd decompression requires compression.zstd or zstandard")


def _zstd_compress(data: bytes, level: int = 3) -> bytes:
    for mod_name in ("compression.zstd", "zstandard"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if mod_name == "compression.zstd":
            return bytes(mod.compress(data, level=level))
        return bytes(mod.ZstdCompressor(level=level).compress(data))
    raise InvalidInputError("zstd compression requires compression.zstd or zstandard")


def _verify_media_source_blob(
    source: AtifV2MediaSource, blobs: Mapping[str, bytes], *, require_archive_blob: bool
) -> None:
    uri_hex = _blob_path_sha256(source.uri) if source.uri else None
    dig_hex = _parse_sha256_hex(source.digest, "MediaSource.digest") if source.digest else None
    if uri_hex is not None and dig_hex is not None:
        _chk(uri_hex == dig_hex, f"ATIF blob uri/digest mismatch: {uri_hex} != {dig_hex}", IntegrityError)
    expected = dig_hex or uri_hex
    if expected is None:
        return
    blob = blobs.get(expected)
    if blob is None:
        if require_archive_blob and uri_hex is not None:
            raise IntegrityError(f"missing ATIF archive blob: {source.uri}")
        return
    actual = hashlib.sha256(blob).hexdigest()
    _chk(actual == expected, f"ATIF blob SHA-256 mismatch: expected {expected}, got {actual}", IntegrityError)
    if source.size_bytes is not None:
        _chk(
            len(blob) == source.size_bytes,
            f"ATIF blob size mismatch: expected {source.size_bytes}, got {len(blob)}",
            IntegrityError,
        )


def _verify_document_blobs(doc: AtifV2Document, blobs: Mapping[str, bytes], *, require_archive_blob: bool) -> None:
    for traj in doc.trajectories:
        for step in traj.steps:
            for part in step.content:
                if part.source is not None:
                    _verify_media_source_blob(part.source, blobs, require_archive_blob=require_archive_blob)
            for action in step.actions:
                for part in action.output:
                    if part.source is not None:
                        _verify_media_source_blob(part.source, blobs, require_archive_blob=require_archive_blob)


def _unpack_record_payload(rec: Mapping[str, Any], rec_type: str, ctx: str) -> dict[str, Any]:
    nested = rec.get(rec_type)
    if nested is None and rec_type in ("session_start", "session_end"):
        nested = rec.get("session")
    payload: dict[str, Any] = {}
    if nested is not None:
        payload = copy.deepcopy(dict(_req_map(nested, f"{ctx}.{rec_type}")))
    for k, v in rec.items():
        if k in ("type", rec_type) or (rec_type in ("session_start", "session_end") and k == "session"):
            continue
        if k in payload:
            _chk(payload[k] == v, f"{ctx}: conflicting envelope and payload field {k!r}")
        else:
            payload[k] = copy.deepcopy(v)
    return payload


class _V2StreamState:
    def __init__(self, doc_type: str) -> None:
        self.doc_type = doc_type
        self.sessions: dict[str, dict[str, Any]] = {}
        self.order: list[str] = []
        self.trajs: dict[str, AtifV2Trajectory] = {}
        self.pending_actions: dict[tuple[str, str], tuple[AtifV2Step, AtifV2Action]] = {}
        self.active_sid: str | None = None
        self.active_tid: str | None = None
        self.extensions: list[dict[str, Any]] = []

    def _default_agent(self, sid: str | None) -> tuple[AtifAgent, dict[str, Any]]:
        sess = self.sessions.get(sid or "") or {}
        if isinstance(sess.get("agent"), Mapping):
            return _parse_v2_agent(sess["agent"])
        return AtifAgent(name="unknown", version=""), {}

    def _ensure_traj(self, tid: str | None, sid: str | None, agent_raw: Any = None) -> AtifV2Trajectory:
        use_sid = sid or self.active_sid
        use_tid = tid or self.active_tid or use_sid
        _chk(bool(use_tid), "ATIF v2 record missing trajectory_id and session_id")
        assert use_tid is not None
        if use_tid not in self.trajs:
            if agent_raw is not None:
                agent, agent_extra = _parse_v2_agent(agent_raw)
            else:
                agent, agent_extra = self._default_agent(use_sid)
            self.order.append(use_tid)
            self.trajs[use_tid] = AtifV2Trajectory(
                trajectory_id=use_tid, agent=agent, session_id=use_sid, agent_extra=agent_extra
            )
        elif agent_raw is not None:
            agent, agent_extra = _parse_v2_agent(agent_raw)
            self.trajs[use_tid].agent = agent
            self.trajs[use_tid].agent_extra = agent_extra
        self.active_tid = use_tid
        if use_sid is not None:
            self.active_sid = use_sid
            if self.trajs[use_tid].session_id is None:
                self.trajs[use_tid].session_id = use_sid
        return self.trajs[use_tid]

    def apply_session(self, payload: Mapping[str, Any]) -> None:
        sid = _opt_str(payload.get("session_id"), "session.session_id") or self.active_sid
        _chk(bool(sid), "ATIF v2 session record requires session_id")
        assert sid is not None
        self.active_sid = sid
        merged = self.sessions.setdefault(sid, {})
        for k, v in payload.items():
            merged[k] = copy.deepcopy(v)
        if self.doc_type == "events" and payload.get("agent") is not None:
            tid = _opt_str(payload.get("trajectory_id"), "session.trajectory_id") or sid
            traj = self._ensure_traj(tid, sid, payload.get("agent"))
            if isinstance(payload.get("environments"), list) and not traj.environments:
                traj.environments = copy.deepcopy(payload["environments"])

    def apply_trajectory(self, payload: Mapping[str, Any]) -> None:
        data = copy.deepcopy(dict(payload))
        if data.get("session_id") is None and self.active_sid is not None:
            data["session_id"] = self.active_sid
        if data.get("agent") is None:
            sess = self.sessions.get(data.get("session_id") or "") or {}
            if isinstance(sess.get("agent"), Mapping):
                data["agent"] = copy.deepcopy(sess["agent"])
        traj = AtifV2Trajectory.from_dict(data)
        tid = traj.trajectory_id
        if tid in self.trajs:
            existing_steps = self.trajs[tid].steps
            if not traj.steps and existing_steps:
                traj.steps = existing_steps
        else:
            self.order.append(tid)
        self.trajs[tid] = traj
        self.active_tid = tid
        if traj.session_id is not None:
            self.active_sid = traj.session_id

    def apply_step(self, payload: Mapping[str, Any]) -> None:
        tid = _opt_str(payload.get("trajectory_id"), "step.trajectory_id")
        sid = _opt_str(payload.get("session_id"), "step.session_id")
        traj = self._ensure_traj(tid, sid)
        default_id = (len(traj.steps) + 1) if self.doc_type == "events" else None
        step = AtifV2Step.from_dict(payload, default_step_id=default_id)
        if step.trajectory_id is None:
            step.trajectory_id = traj.trajectory_id
        if step.session_id is None:
            step.session_id = traj.session_id
        traj.steps.append(step)

    def apply_compaction(self, payload: Mapping[str, Any]) -> None:
        tid = _opt_str(payload.get("trajectory_id"), "compaction.trajectory_id")
        sid = _opt_str(payload.get("session_id"), "compaction.session_id")
        traj = self._ensure_traj(tid, sid)
        raw_comp = payload.get("compaction") if isinstance(payload.get("compaction"), Mapping) else payload
        comp = AtifV2Compaction.from_dict(raw_comp)
        step_id = _opt_int(payload.get("step_id"), "compaction.step_id")
        if step_id is None:
            step_id = len(traj.steps) + 1
        content = _parse_v2_content_list(payload.get("content"), "compaction.content")
        if not content and comp.summary:
            content = [AtifV2ContentPart(type="text", text=comp.summary)]
        source = (
            _parse_v2_source(payload, "compaction") if ("source" in payload or "role" in payload) else AtifSource.SYSTEM
        )
        step = AtifV2Step(
            step_id=step_id,
            source=source,
            trajectory_id=traj.trajectory_id,
            session_id=traj.session_id,
            content=content,
            compaction=comp,
            timestamp=_opt_str(payload.get("timestamp"), "compaction.timestamp"),
            start_time=_opt_str(payload.get("start_time"), "compaction.start_time"),
            end_time=_opt_str(payload.get("end_time"), "compaction.end_time"),
            is_copied_context=True,
        )
        traj.steps.append(step)

    def apply_action_start(self, payload: Mapping[str, Any]) -> None:
        tid = _opt_str(payload.get("trajectory_id"), "action_start.trajectory_id")
        sid = _opt_str(payload.get("session_id"), "action_start.session_id")
        traj = self._ensure_traj(tid, sid)
        action = AtifV2Action.from_dict(payload)
        if not traj.steps or traj.steps[-1].source is not AtifSource.AGENT:
            step = AtifV2Step(
                step_id=len(traj.steps) + 1,
                source=AtifSource.AGENT,
                trajectory_id=traj.trajectory_id,
                session_id=traj.session_id,
                timestamp=action.start_time,
            )
            traj.steps.append(step)
        step = traj.steps[-1]
        step.actions.append(action)
        step.content.append(AtifV2ContentPart(type="action", action_id=action.action_id))
        self.pending_actions[(traj.trajectory_id, action.action_id)] = (step, action)

    def apply_action_end(self, payload: Mapping[str, Any]) -> None:
        tid = _opt_str(payload.get("trajectory_id"), "action_end.trajectory_id")
        sid = _opt_str(payload.get("session_id"), "action_end.session_id")
        traj = self._ensure_traj(tid, sid)
        aid = _req_str(
            _alias(payload, "action_id", "tool_call_id", "action_end") or payload.get("id"),
            "action_end.action_id",
        )
        pending = self.pending_actions.pop((traj.trajectory_id, aid), None)
        if pending is None:
            self.apply_action_start(payload)
            return
        _, action = pending
        raw_out = _alias(payload, "output", "outputs", "action_end")
        if raw_out is None:
            raw_out = _alias(payload, "observations", "observation", "action_end")
        if raw_out is not None:
            action.output = _parse_v2_content_list(raw_out, "action_end.output")
        if payload.get("status") is not None:
            action.status = _req_str(payload["status"], "action_end.status")
        if payload.get("errored") is not None:
            action.errored = bool(_opt_bool(payload["errored"], "action_end.errored"))
        if "error" in payload and payload["error"] is not None:
            action.error = copy.deepcopy(payload["error"])
            action.errored = True
        if (action.status or "").lower() in ("error", "failed", "failure"):
            action.errored = True
        if payload.get("end_time") is not None:
            action.end_time = _req_str(payload["end_time"], "action_end.end_time")
        if payload.get("metrics") is not None:
            action.metrics = _opt_map(payload["metrics"], "action_end.metrics")
        can = _alias(payload, "canonical", "canonical_action", "action_end")
        if can is not None:
            action.canonical = _opt_map(can, "action_end.canonical")
        action.validate()

    def apply_session_end(self, payload: Mapping[str, Any]) -> None:
        sid = _opt_str(payload.get("session_id"), "session_end.session_id") or self.active_sid
        tid = _opt_str(payload.get("trajectory_id"), "session_end.trajectory_id") or self.active_tid or sid
        if sid is not None:
            sess = self.sessions.setdefault(sid, {"session_id": sid})
            for k, v in payload.items():
                sess[k] = copy.deepcopy(v)
        if tid is not None and tid in self.trajs:
            traj = self.trajs[tid]
            if payload.get("status") is not None:
                traj.status = _req_str(payload["status"], "session_end.status")
            if payload.get("final_metrics") is not None:
                traj.final_metrics = _opt_map(payload["final_metrics"], "session_end.final_metrics")
            if payload.get("reward") is not None:
                traj.reward = _opt_float(payload["reward"], "session_end.reward")
            elif isinstance(traj.final_metrics, Mapping) and traj.final_metrics.get("reward") is not None:
                traj.reward = _opt_float(traj.final_metrics["reward"], "session_end.final_metrics.reward")
            if isinstance(payload.get("extensions"), Mapping):
                traj.extensions.update(copy.deepcopy(dict(payload["extensions"])))

    def apply_event(self, rec: Mapping[str, Any], ctx: str) -> None:
        _chk(self.doc_type == "events", f"{ctx}: 'event' record requires document_type='events'")
        payload = _unpack_record_payload(rec, "event", ctx)
        kind = _opt_str(payload.get("event_type"), f"{ctx}.event_type") or _opt_str(payload.get("kind"), f"{ctx}.kind")
        if kind is None and isinstance(rec.get("event"), Mapping):
            kind = _opt_str(rec["event"].get("type"), f"{ctx}.event.type")
        _chk(bool(kind), f"{ctx}: event record requires event_type or kind")
        assert kind is not None
        low = kind.lower()
        if low in ("session_start", "session"):
            self.apply_session(payload)
        elif low == "trajectory":
            self.apply_trajectory(payload)
        elif low in ("step", "message", "turn"):
            self.apply_step(payload)
        elif low in ("action_start", "action"):
            self.apply_action_start(payload)
        elif low == "action_end":
            self.apply_action_end(payload)
        elif low == "compaction":
            self.apply_compaction(payload)
        elif low == "session_end":
            self.apply_session_end(payload)
        else:
            raise InvalidInputError(f"{ctx}: unknown ATIF v2 event kind {kind!r}")


def parse_atif_v2_jsonl(
    raw: str | bytes | bytearray | memoryview,
    *,
    blobs: Mapping[str, bytes] | None = None,
    verify_blobs: bool = True,
    require_archive_blobs: bool = False,
) -> AtifV2Document:
    """Parse an ATIF-v2.0 NDJSON stream (`.atif.jsonl` or `.atif-e.jsonl`) fail-closed."""
    if isinstance(raw, (bytes, bytearray, memoryview)):
        try:
            text = bytes(raw).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise InvalidInputError(f"ATIF v2 NDJSON UTF-8 decode failed: {exc}") from exc
    else:
        text = _req_str(raw, "ATIF v2 NDJSON")
    if text.startswith("\ufeff"):
        text = text[1:]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    _chk(bool(lines), "empty ATIF v2 NDJSON stream")
    parsed_records: list[dict[str, Any]] = []
    for idx, line in enumerate(lines, 1):
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise InvalidInputError(f"ATIF v2 NDJSON line {idx}: invalid JSON: {exc}") from exc
        _chk(isinstance(obj, dict), f"ATIF v2 NDJSON line {idx}: expected a JSON object")
        parsed_records.append(obj)
    head = parsed_records[0]
    _chk(head.get("type") == "meta", "ATIF v2 NDJSON line 1 must have type='meta'")
    _chk(head.get("meta") is not None, "ATIF v2 NDJSON line 1 missing 'meta' object")
    meta = AtifV2Meta.from_dict(head["meta"])
    state = _V2StreamState(meta.document_type)
    for idx, rec in enumerate(parsed_records[1:], 2):
        ctx = f"ATIF v2 NDJSON line {idx}"
        rec_type = _req_str(rec.get("type"), f"{ctx}.type")
        _chk(rec_type != "meta", f"{ctx}: duplicate 'meta' header record")
        _chk(rec_type in ATIF_V2_RECORD_TYPES, f"{ctx}: unknown ATIF v2 record type {rec_type!r}")
        if rec_type == "event":
            state.apply_event(rec, ctx)
        elif rec_type in ("session", "session_start"):
            state.apply_session(_unpack_record_payload(rec, rec_type, ctx))
        elif rec_type == "trajectory":
            state.apply_trajectory(_unpack_record_payload(rec, rec_type, ctx))
        elif rec_type == "step":
            state.apply_step(_unpack_record_payload(rec, rec_type, ctx))
        elif rec_type == "action_start":
            _chk(meta.document_type == "events", f"{ctx}: 'action_start' requires document_type='events'")
            state.apply_action_start(_unpack_record_payload(rec, rec_type, ctx))
        elif rec_type == "action_end":
            _chk(meta.document_type == "events", f"{ctx}: 'action_end' requires document_type='events'")
            state.apply_action_end(_unpack_record_payload(rec, rec_type, ctx))
        elif rec_type == "compaction":
            state.apply_compaction(_unpack_record_payload(rec, rec_type, ctx))
        elif rec_type == "session_end":
            state.apply_session_end(_unpack_record_payload(rec, rec_type, ctx))
        elif rec_type == "extension":
            state.extensions.append(copy.deepcopy(rec))
    trajectories = [state.trajs[tid] for tid in state.order]
    blob_map = dict(blobs) if blobs is not None else {}
    doc = AtifV2Document(
        meta=meta,
        trajectories=trajectories,
        sessions=state.sessions,
        records=parsed_records,
        blobs=blob_map,
        extensions=state.extensions,
    )
    doc.validate()
    if verify_blobs:
        _verify_document_blobs(doc, blob_map, require_archive_blob=require_archive_blobs)
    return doc


def _validate_tar_member_name(name: str) -> str:
    _chk(bool(name) and not name.startswith("/"), f"unsafe tar member path: {name!r}")
    norm = name[2:] if name.startswith("./") else name
    parts = norm.split("/")
    _chk(not any(p in ("", "..") for p in parts if p != ""), f"unsafe tar member path: {name!r}")
    _chk(".." not in parts, f"tar path traversal rejected: {name!r}")
    return norm


def read_atif_v2_archive(
    source: str | os.PathLike[str] | bytes | bytearray | memoryview | io.BufferedIOBase,
    *,
    max_archive_bytes: int = _DEFAULT_MAX_ARCHIVE_BYTES,
    verify_blobs: bool = True,
) -> AtifV2Document:
    """Read an ATIF-v2.0 `.atif.tar` or `.atif.tar.zst` archive with strict SHA-256 blob verification."""
    if isinstance(source, (str, os.PathLike)):
        raw = Path(source).read_bytes()
    elif isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
    elif hasattr(source, "read"):
        raw = bytes(source.read())
    else:
        raise InvalidInputError(f"unsupported ATIF archive source: {type(source).__name__}")
    _chk(bool(raw), "empty ATIF archive")
    tar_bytes = _zstd_decompress(raw, max_archive_bytes) if raw.startswith(_ZSTD_MAGIC) else raw
    _chk(len(tar_bytes) <= max_archive_bytes, "ATIF tar archive exceeds max_archive_bytes")
    blobs: dict[str, bytes] = {}
    ndjson_entries: list[tuple[str, bytes]] = []
    total_read = 0
    try:
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tf:
            for member in tf.getmembers():
                norm = _validate_tar_member_name(member.name)
                if member.isdir():
                    continue
                _chk(member.isfile(), f"unsupported non-regular tar entry: {member.name!r}")
                _chk(member.size >= 0, f"invalid tar entry size: {member.name!r}")
                total_read += member.size
                _chk(total_read <= max_archive_bytes, "ATIF archive extracted size exceeds limit")
                extracted = tf.extractfile(member)
                _chk(extracted is not None, f"unreadable tar entry: {member.name!r}")
                assert extracted is not None
                data = extracted.read()
                blob_hex = _blob_path_sha256(norm)
                if blob_hex is not None:
                    actual = hashlib.sha256(data).hexdigest()
                    _chk(
                        actual == blob_hex,
                        f"ATIF archive blob SHA-256 mismatch for {norm}: expected {blob_hex}, got {actual}",
                        IntegrityError,
                    )
                    if blob_hex in blobs:
                        _chk(blobs[blob_hex] == data, f"conflicting duplicate blob {blob_hex}", IntegrityError)
                    blobs[blob_hex] = data
                elif norm.endswith(".atif.jsonl") or norm.endswith(".atif-e.jsonl"):
                    ndjson_entries.append((norm, data))
    except tarfile.TarError as exc:
        raise InvalidInputError(f"invalid ATIF tar archive: {exc}") from exc
    _chk(
        len(ndjson_entries) == 1,
        f"ATIF archive must contain exactly 1 .atif(.jsonl|-e.jsonl) entry, got {len(ndjson_entries)}",
    )
    return parse_atif_v2_jsonl(
        ndjson_entries[0][1],
        blobs=blobs,
        verify_blobs=verify_blobs,
        require_archive_blobs=verify_blobs,
    )


def write_atif_v2_archive(
    doc: AtifV2Document,
    target: str | os.PathLike[str] | None = None,
    *,
    compress: bool = False,
    compression_level: int = 3,
    archive_name: str | None = None,
    sharded_blobs: bool = True,
) -> bytes:
    """Package an `AtifV2Document` and its content-addressed blobs into `.atif.tar` or `.atif.tar.zst`."""
    doc.validate()
    default_name = "events.atif-e.jsonl" if doc.meta.document_type == "events" else "trajectory.atif.jsonl"
    entry_name = archive_name or default_name
    _validate_tar_member_name(entry_name)
    ndjson_bytes = doc.to_jsonl().encode("utf-8")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:") as tf:
        info = tarfile.TarInfo(name=entry_name)
        info.size = len(ndjson_bytes)
        tf.addfile(info, io.BytesIO(ndjson_bytes))
        for hex_key in sorted(doc.blobs):
            expected = _parse_sha256_hex(hex_key, "blob key")
            blob_bytes = doc.blobs[hex_key]
            actual = hashlib.sha256(blob_bytes).hexdigest()
            _chk(actual == expected, f"cannot archive tampered blob: expected {expected}, got {actual}", IntegrityError)
            path = f"blobs/sha256/{expected[:2]}/{expected}" if sharded_blobs else f"blobs/sha256/{expected}"
            binfo = tarfile.TarInfo(name=path)
            binfo.size = len(blob_bytes)
            tf.addfile(binfo, io.BytesIO(blob_bytes))
    out = _zstd_compress(buf.getvalue(), level=compression_level) if compress else buf.getvalue()
    if target is not None:
        Path(target).write_bytes(out)
    return out


def _upgrade_v1_message_parts(message: Any) -> list[AtifV2ContentPart]:
    if message is None or message == "":
        return []
    if isinstance(message, str):
        return [AtifV2ContentPart(type="text", text=message)]
    parts: list[AtifV2ContentPart] = []
    for raw in _req_list(message, "v1.message"):
        m = _req_map(raw, "v1.message[]")
        ptype = _opt_str(m.get("type"), "v1.message[].type") or "text"
        if isinstance(m.get("text"), str) and ptype == "text":
            extra = _extra_fields(m, frozenset({"type", "text"}))
            parts.append(AtifV2ContentPart(type="text", text=m["text"], extra=extra))
        elif (
            isinstance(m.get("source"), Mapping)
            and isinstance(m["source"].get("media_type"), str)
            and ("path" in m["source"] or "uri" in m["source"])
        ):
            src_map = dict(m["source"])
            src = AtifV2MediaSource.from_dict(src_map)
            extra = _extra_fields(m, frozenset({"type", "source"}))
            v1_ext = {ATIF_V1_COMPAT_EXT: {"raw_part": copy.deepcopy(dict(m))}}
            parts.append(AtifV2ContentPart(type=ptype, source=src, extensions=v1_ext, extra=extra))
        else:
            v1_ext = {ATIF_V1_COMPAT_EXT: {"raw_part": copy.deepcopy(dict(m))}}
            parts.append(AtifV2ContentPart(type=ptype, data=copy.deepcopy(dict(m)), extensions=v1_ext))
    return parts


def _upgrade_v1_step(raw_step: Mapping[str, Any]) -> AtifV2Step:
    step_id = _req_int(raw_step.get("step_id"), "v1.step.step_id")
    source = _parse_source(raw_step.get("source"), "v1.step.source")
    content: list[AtifV2ContentPart] = []
    rc = _opt_str(raw_step.get("reasoning_content"), "v1.step.reasoning_content")
    if rc is not None:
        content.append(AtifV2ContentPart(type="reasoning", reasoning=AtifV2Reasoning(text=rc)))
    content.extend(_upgrade_v1_message_parts(raw_step.get("message")))
    obs_raw = raw_step.get("observation")
    obs_list = (
        _req_list(_req_map(obs_raw, "v1.observation").get("results"), "v1.observation.results")
        if obs_raw is not None
        else []
    )
    by_call: dict[str, list[dict[str, Any]]] = {}
    unmatched: list[dict[str, Any]] = []
    raw_calls = _req_list(raw_step.get("tool_calls") or [], "v1.step.tool_calls")
    call_ids = {
        _req_str(_req_map(c, "v1.tool_call").get("tool_call_id"), "v1.tool_call.tool_call_id") for c in raw_calls
    }
    for obs in obs_list:
        om = dict(_req_map(obs, "v1.observation.result"))
        cid = _alias(om, "source_call_id", "tool_call_id", "v1.observation.result")
        if isinstance(cid, str) and cid in call_ids:
            by_call.setdefault(cid, []).append(om)
        else:
            unmatched.append(copy.deepcopy(om))
    actions: list[AtifV2Action] = []
    for raw_call in raw_calls:
        cm = _req_map(raw_call, "v1.tool_call")
        cid = _req_str(cm.get("tool_call_id"), "v1.tool_call.tool_call_id")
        fn_name = _req_str(_alias(cm, "function_name", "name", "v1.tool_call"), "v1.tool_call.function_name")
        matched_obs = by_call.pop(cid, [])
        out_parts: list[AtifV2ContentPart] = []
        sub_refs: list[dict[str, Any]] = []
        for om in matched_obs:
            out_parts.extend(_upgrade_v1_message_parts(om.get("content")))
            for ref in om.get("subagent_trajectory_ref") or []:
                sub_refs.append(copy.deepcopy(dict(_req_map(ref, "v1.subagent_trajectory_ref"))))
        act_ext: dict[str, Any] = {}
        if sub_refs or matched_obs:
            act_ext[ATIF_V1_COMPAT_EXT] = {
                "observation_results": copy.deepcopy(matched_obs),
                "subagent_trajectory_ref": sub_refs,
            }
        sub_tid = sub_refs[0]["session_id"] if sub_refs and isinstance(sub_refs[0].get("session_id"), str) else None
        actions.append(
            AtifV2Action(
                action_id=cid,
                name=fn_name,
                arguments=copy.deepcopy(cm.get("arguments", {})),
                output=out_parts,
                executor="client",
                type="function",
                subagent_trajectory_id=sub_tid,
                extensions=act_ext,
            )
        )
        content.append(AtifV2ContentPart(type="action", action_id=cid))
    v1_step_meta: dict[str, Any] = {}
    if unmatched:
        v1_step_meta["unmatched_observations"] = unmatched
    if "message" in raw_step:
        v1_step_meta["message_is_str"] = isinstance(raw_step["message"], str)
    if "extra" in raw_step:
        v1_step_meta["extra"] = copy.deepcopy(raw_step["extra"])
    raw_metrics = _opt_map(raw_step.get("metrics"), "v1.step.metrics")
    v2_metrics: dict[str, Any] | None = None
    if raw_metrics is not None:
        v2_metrics = copy.deepcopy(raw_metrics)
        if "prompt_tokens" in raw_metrics and "input_tokens" not in v2_metrics:
            v2_metrics["input_tokens"] = raw_metrics["prompt_tokens"]
        if "completion_tokens" in raw_metrics and "output_tokens" not in v2_metrics:
            v2_metrics["output_tokens"] = raw_metrics["completion_tokens"]
        if "cached_tokens" in raw_metrics and "cache_read_tokens" not in v2_metrics:
            v2_metrics["cache_read_tokens"] = raw_metrics["cached_tokens"]
        v1_step_meta["metrics"] = copy.deepcopy(raw_metrics)
    copied = _alias(raw_step, "is_copied_context", "copied_context", "v1.step")
    step_ext: dict[str, Any] = {ATIF_V1_COMPAT_EXT: v1_step_meta} if v1_step_meta else {}
    return AtifV2Step(
        step_id=step_id,
        source=source,
        content=content,
        actions=actions,
        timestamp=_opt_str(raw_step.get("timestamp"), "v1.step.timestamp"),
        model_name=_opt_str(raw_step.get("model_name"), "v1.step.model_name"),
        metrics=v2_metrics,
        is_copied_context=_opt_bool(copied, "v1.step.is_copied_context"),
        reasoning_effort=copy.deepcopy(raw_step.get("reasoning_effort")) if "reasoning_effort" in raw_step else None,
        extensions=step_ext,
    )


def upgrade_v1_to_v2(source: AtifTrajectory | Mapping[str, Any] | str | bytes) -> AtifV2Document:
    """Losslessly upgrade an ATIF v1.0-v1.8 trajectory to a canonical `AtifV2Document`."""
    if isinstance(source, AtifTrajectory):
        raw: dict[str, Any] = {
            "schema_version": source.schema_version,
            "session_id": source.session_id,
            "agent": {
                "name": source.agent.name,
                "version": source.agent.version,
                **({"model_name": source.agent.model_name} if source.agent.model_name is not None else {}),
            },
            "steps": [
                {
                    "step_id": s.step_id,
                    "source": s.source.value,
                    "message": copy.deepcopy(s.message),
                    **({"timestamp": s.timestamp} if s.timestamp is not None else {}),
                    **({"model_name": s.model_name} if s.model_name is not None else {}),
                    **({"reasoning_content": s.reasoning_content} if s.reasoning_content is not None else {}),
                    **(
                        {
                            "tool_calls": [
                                {
                                    "tool_call_id": c.tool_call_id,
                                    "function_name": c.function_name,
                                    "arguments": copy.deepcopy(c.arguments),
                                }
                                for c in s.tool_calls
                            ]
                        }
                        if s.tool_calls
                        else {}
                    ),
                    **(
                        {
                            "observation": {
                                "results": [
                                    {
                                        **(
                                            {"source_call_id": o.source_call_id} if o.source_call_id is not None else {}
                                        ),
                                        "content": copy.deepcopy(o.content),
                                        **(
                                            {
                                                "subagent_trajectory_ref": [
                                                    {"session_id": sid} for sid in o.subagent_session_ids
                                                ]
                                            }
                                            if o.subagent_session_ids
                                            else {}
                                        ),
                                    }
                                    for o in s.observations
                                ]
                            }
                        }
                        if s.observations
                        else {}
                    ),
                }
                for s in source.steps
            ],
            **({"extra": {"reward": source.reward}} if source.reward is not None else {}),
        }
    elif isinstance(source, (bytes, bytearray, memoryview)):
        raw = _req_map(json.loads(bytes(source).decode("utf-8")), "ATIF v1")
        raw = dict(raw)
    elif isinstance(source, str):
        try:
            raw = dict(_req_map(json.loads(source), "ATIF v1"))
        except json.JSONDecodeError as exc:
            raise InvalidInputError(f"ATIF v1 JSON parse failed: {exc}") from exc
    elif isinstance(source, Mapping):
        raw = dict(source)
    else:
        raise InvalidInputError(f"expected ATIF v1 trajectory, got {type(source).__name__}")
    orig_version = _opt_str(raw.get("schema_version"), "v1.schema_version") or DEFAULT_ATIF_SCHEMA_VERSION
    _chk(orig_version.startswith(ATIF_SCHEMA_PREFIX), f"not an ATIF v1 document: {orig_version!r}")
    minor = orig_version[len(ATIF_SCHEMA_PREFIX) :]
    _chk(bool(minor) and minor.isascii() and minor.isdigit(), f"invalid ATIF v1 schema_version: {orig_version!r}")
    sid = _req_str(raw.get("session_id"), "v1.session_id")
    _chk(bool(sid), "v1.session_id required")
    agent_raw = _req_map(raw.get("agent"), "v1.agent")
    agent, agent_extra = _parse_v2_agent(agent_raw)
    _chk(bool(agent.name and agent.version), "v1.agent name and version required")
    v2_steps = [_upgrade_v1_step(_req_map(s, "v1.step")) for s in _req_list(raw.get("steps") or [], "v1.steps")]
    for step in v2_steps:
        step.trajectory_id = sid
        step.session_id = sid
    v1_compat: dict[str, Any] = {"schema_version": orig_version}
    for key in ("notes", "continued_trajectory_ref", "extra", "final_metrics"):
        if key in raw:
            v1_compat[key] = copy.deepcopy(raw[key])
    extra_unknown = _extra_fields(
        raw,
        frozenset(
            {
                "schema_version",
                "session_id",
                "agent",
                "steps",
                "notes",
                "continued_trajectory_ref",
                "extra",
                "final_metrics",
            }
        ),
    )
    if extra_unknown:
        v1_compat["unknown_root_fields"] = extra_unknown
    reward = None
    if isinstance(raw.get("extra"), Mapping) and raw["extra"].get("reward") is not None:
        reward = _opt_float(raw["extra"]["reward"], "v1.extra.reward")
    traj = AtifV2Trajectory(
        trajectory_id=sid,
        session_id=sid,
        agent=agent,
        steps=v2_steps,
        schema_version=ATIF_V2_SCHEMA_VERSION,
        notes=_opt_str(raw.get("notes"), "v1.notes"),
        reward=reward,
        final_metrics=_opt_map(raw.get("final_metrics"), "v1.final_metrics"),
        agent_extra=agent_extra,
        extensions={ATIF_V1_COMPAT_EXT: v1_compat},
    )
    doc = AtifV2Document(
        meta=AtifV2Meta(schema_version=ATIF_V2_SCHEMA_VERSION, document_type="trajectories"),
        trajectories=[traj],
    )
    doc.validate()
    return doc


def downgrade_v2_to_v1(source: AtifV2Document | AtifV2Trajectory) -> dict[str, Any]:
    """Convert an ATIF v2.0 trajectory back to ATIF v1.x using `com.harborframework.v1` when present."""
    if isinstance(source, AtifV2Document):
        _chk(len(source.trajectories) == 1, "downgrade_v2_to_v1 requires a single-trajectory document")
        traj = source.trajectories[0]
    else:
        traj = source
    traj.validate()
    v1_root = traj.extensions.get(ATIF_V1_COMPAT_EXT) or {}
    agent_dict = _agent_to_v2_dict(traj.agent, traj.agent_extra)
    agent_dict.setdefault("version", "0")
    out: dict[str, Any] = {
        "schema_version": v1_root.get("schema_version", "ATIF-v1.8"),
        "session_id": traj.session_id or traj.trajectory_id,
        "agent": agent_dict,
        "steps": [],
    }
    for key in ("notes", "continued_trajectory_ref", "extra", "final_metrics"):
        if key in v1_root:
            out[key] = copy.deepcopy(v1_root[key])
    if "notes" not in out and traj.notes is not None:
        out["notes"] = traj.notes
    if "final_metrics" not in out and traj.final_metrics is not None:
        out["final_metrics"] = copy.deepcopy(traj.final_metrics)
    if traj.reward is not None and "extra" not in out:
        out["extra"] = {"reward": traj.reward}
    for k, v in (v1_root.get("unknown_root_fields") or {}).items():
        out[k] = copy.deepcopy(v)
    for step in traj.steps:
        out["steps"].append(_downgrade_v2_step(step))
    return out


def _downgrade_v2_step(step: AtifV2Step) -> dict[str, Any]:
    v1_meta = step.extensions.get(ATIF_V1_COMPAT_EXT) or {}
    msg_parts: list[Any] = []
    reasoning_parts: list[str] = []
    for part in step.content:
        if part.reasoning is not None:
            reasoning_parts.append(part.reasoning.text)
        elif part.type == "action":
            continue
        elif part.text is not None:
            msg_parts.append({"type": "text", "text": part.text, **copy.deepcopy(part.extra)})
        elif isinstance((part.extensions.get(ATIF_V1_COMPAT_EXT) or {}).get("raw_part"), Mapping):
            msg_parts.append(copy.deepcopy(part.extensions[ATIF_V1_COMPAT_EXT]["raw_part"]))
        elif part.source is not None:
            src_d = part.source.to_dict()
            if "uri" in src_d and "path" not in src_d:
                src_d["path"] = src_d.pop("uri")
            msg_parts.append({"type": part.type, "source": src_d, **copy.deepcopy(part.extra)})
        elif part.data is not None:
            msg_parts.append(copy.deepcopy(part.data))
    if not msg_parts:
        message: Any = ""
    elif v1_meta.get("message_is_str", True) and len(msg_parts) == 1 and set(msg_parts[0].keys()) == {"type", "text"}:
        message = msg_parts[0]["text"]
    else:
        message = msg_parts
    st: dict[str, Any] = {"step_id": step.step_id, "source": step.source.value, "message": message}
    if step.effective_timestamp() is not None:
        st["timestamp"] = step.effective_timestamp()
    if step.model_name is not None:
        st["model_name"] = step.model_name
    if reasoning_parts:
        st["reasoning_content"] = "\n".join(reasoning_parts)
    if step.is_copied_context is not None:
        st["is_copied_context"] = step.is_copied_context
    if step.reasoning_effort is not None:
        st["reasoning_effort"] = copy.deepcopy(step.reasoning_effort)
    tool_calls: list[dict[str, Any]] = []
    obs_results: list[dict[str, Any]] = []
    for action in step.actions:
        tool_calls.append(
            {
                "tool_call_id": action.action_id,
                "function_name": action.name,
                "arguments": copy.deepcopy(action.arguments),
            }
        )
        act_v1 = action.extensions.get(ATIF_V1_COMPAT_EXT) or {}
        if act_v1.get("observation_results"):
            obs_results.extend(copy.deepcopy(act_v1["observation_results"]))
        elif action.output or action.error is not None:
            content_val = atif_v2_content_to_plain_text(action.output) if action.output else str(action.error)
            entry: dict[str, Any] = {"source_call_id": action.action_id, "content": content_val}
            if action.subagent_trajectory_id:
                entry["subagent_trajectory_ref"] = [{"session_id": action.subagent_trajectory_id}]
            obs_results.append(entry)
    obs_results.extend(copy.deepcopy(v1_meta.get("unmatched_observations") or []))
    if tool_calls:
        st["tool_calls"] = tool_calls
    if obs_results:
        st["observation"] = {"results": obs_results}
    if "metrics" in v1_meta:
        st["metrics"] = copy.deepcopy(v1_meta["metrics"])
    elif step.metrics is not None:
        st["metrics"] = copy.deepcopy(step.metrics)
    if "extra" in v1_meta:
        st["extra"] = copy.deepcopy(v1_meta["extra"])
    return st


def is_atif_v2(source: Any) -> bool:
    """Return True if `source` looks like an ATIF-v2.0 object, NDJSON stream, JSON document, or archive."""
    if isinstance(source, (AtifV2Document, AtifV2Trajectory)):
        return True
    if isinstance(source, Path):
        low = source.name.lower()
        if low.endswith((".atif.jsonl", ".atif-e.jsonl", ".atif.tar", ".atif.tar.zst")):
            return True
        if source.is_file():
            return is_atif_v2(source.read_bytes())
        return False
    if isinstance(source, Mapping):
        if source.get("schema_version") == ATIF_V2_SCHEMA_VERSION:
            return True
        meta = source.get("meta")
        return (
            source.get("type") == "meta"
            and isinstance(meta, Mapping)
            and meta.get("schema_version") == ATIF_V2_SCHEMA_VERSION
        )
    if isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
        if raw.startswith(_ZSTD_MAGIC) or (len(raw) > 262 and raw[257:262] == b"ustar"):
            return True
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return False
        return is_atif_v2(text)
    if isinstance(source, str):
        stripped = source.lstrip("\ufeff \t\r\n")
        if not stripped.startswith("{"):
            return False
        first_line = stripped.splitlines()[0]
        try:
            obj = json.loads(first_line)
        except json.JSONDecodeError:
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                return False
        return isinstance(obj, Mapping) and is_atif_v2(obj)
    return False


def load_atif(source: Any, *, verify_blobs: bool = True) -> AtifTrajectory | AtifV2Document:
    """Load an ATIF v1.x trajectory or ATIF v2.0 NDJSON/JSON/archive document."""
    if isinstance(source, (AtifTrajectory, AtifV2Document)):
        return source
    if isinstance(source, AtifV2Trajectory):
        source.validate()
        return AtifV2Document(meta=AtifV2Meta(), trajectories=[source])
    if isinstance(source, Path):
        raw = source.read_bytes()
        if raw.startswith(_ZSTD_MAGIC) or (len(raw) > 262 and raw[257:262] == b"ustar"):
            return read_atif_v2_archive(raw, verify_blobs=verify_blobs)
        return load_atif(raw, verify_blobs=verify_blobs)
    if isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
        if raw.startswith(_ZSTD_MAGIC) or (len(raw) > 262 and raw[257:262] == b"ustar"):
            return read_atif_v2_archive(raw, verify_blobs=verify_blobs)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise InvalidInputError(f"ATIF UTF-8 decode failed: {exc}") from exc
        return load_atif(text, verify_blobs=verify_blobs)
    if isinstance(source, str):
        stripped = source.lstrip("\ufeff \t\r\n")
        _chk(bool(stripped), "empty ATIF input")
        first_line = stripped.splitlines()[0]
        try:
            head = json.loads(first_line)
        except json.JSONDecodeError:
            head = None
        if isinstance(head, Mapping) and head.get("type") == "meta":
            return parse_atif_v2_jsonl(stripped, verify_blobs=verify_blobs)
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise InvalidInputError(f"ATIF JSON parse failed: {exc}") from exc
        return load_atif(data, verify_blobs=verify_blobs)
    if isinstance(source, Mapping):
        if source.get("schema_version") == ATIF_V2_SCHEMA_VERSION:
            traj = AtifV2Trajectory.from_dict(source)
            traj.validate()
            return AtifV2Document(meta=AtifV2Meta(), trajectories=[traj])
        traj1 = AtifTrajectory.from_dict(source)
        traj1.validate()
        return traj1
    raise InvalidInputError(f"expected ATIF input, got {type(source).__name__}")


def _run_record_to_v2_doc(run: Any, *, preserve_raw: bool = False) -> AtifV2Document:
    raw_atif = getattr(run, "atif", None)
    if isinstance(raw_atif, str) and raw_atif.strip():
        if is_atif_v2(raw_atif):
            doc = load_atif(raw_atif)
            assert isinstance(doc, AtifV2Document)
            return doc
        if not preserve_raw:
            return upgrade_v1_to_v2(raw_atif)
    run_id = str(getattr(run, "run_id"))
    tags = dict(getattr(run, "tags", None) or {})
    session_id = str(tags.get("session_id") or run_id)
    model_id = str(getattr(run, "model_id", "unknown") or "unknown")
    steps: list[AtifV2Step] = []
    for idx, st in enumerate(getattr(run, "steps", ()) or (), 1):
        role_val = str(getattr(st, "role", "Assistant")).lower()
        if hasattr(getattr(st, "role", None), "value"):
            role_val = str(st.role.value).lower()
        attrs = dict(getattr(st, "attributes", None) or {})
        if role_val == "toolresult":
            _attach_tool_result_to_last_step(steps, st, attrs)
            continue
        source = (
            AtifSource.SYSTEM
            if role_val in ("system", "developer")
            else (AtifSource.USER if role_val == "user" else AtifSource.AGENT)
        )
        content = _run_step_content(st, role_val, attrs)
        actions = _run_step_actions(st, attrs)
        comp = AtifV2Compaction.from_dict(attrs["compaction"]) if isinstance(attrs.get("compaction"), Mapping) else None
        metrics: dict[str, Any] = {}
        if isinstance(attrs.get("metrics"), Mapping):
            metrics.update(copy.deepcopy(dict(attrs["metrics"])))
        toks = list(getattr(st, "tokens", ()) or ())
        if toks and source is AtifSource.AGENT and tags.get("logged_ids"):
            metrics.setdefault("completion_token_ids", toks)
        lp = getattr(st, "logprobs", None)
        if lp is not None:
            metrics.setdefault("logprobs", list(lp))
        ts_ns = int(getattr(st, "timestamp_ns", 0) or 0)
        ts_str = _ns_to_iso(ts_ns) if ts_ns > 0 else _opt_str(attrs.get("timestamp"), "step.timestamp")
        steps.append(
            AtifV2Step(
                step_id=len(steps) + 1,
                source=source,
                trajectory_id=run_id,
                session_id=session_id,
                content=content,
                actions=actions,
                compaction=comp,
                timestamp=ts_str,
                model_name=model_id if source is AtifSource.AGENT else None,
                metrics=metrics or None,
                extensions={"com.maxq.v1": {"step_index": idx - 1, "attributes": copy.deepcopy(attrs)}}
                if attrs
                else {},
            )
        )
    status_val = getattr(run, "status", None)
    status_str = (
        str(status_val.value).lower()
        if hasattr(status_val, "value")
        else (str(status_val).lower() if status_val else None)
    )
    traj = AtifV2Trajectory(
        trajectory_id=run_id,
        session_id=session_id,
        agent=AtifAgent(name="maxq", version="1", model_name=model_id),
        steps=steps,
        status=status_str,
        reward=_opt_float(getattr(run, "total_reward", None), "RunRecord.total_reward"),
        extensions={"com.maxq.v1": {"dataset": getattr(run, "dataset", None), "tags": copy.deepcopy(tags)}},
    )
    return AtifV2Document(meta=AtifV2Meta(), trajectories=[traj])


def _ns_to_iso(ts_ns: int) -> str:
    sec, rem = divmod(ts_ns, 1_000_000_000)
    dt = datetime.datetime.fromtimestamp(sec, tz=datetime.timezone.utc)
    ms = rem // 1_000_000
    return dt.strftime("%Y-%m-%dT%H:%M:%S") + f".{ms:03d}Z"


def _attach_tool_result_to_last_step(steps: list[AtifV2Step], st: Any, attrs: Mapping[str, Any]) -> None:
    call_id = attrs.get("tool_call_id") or attrs.get("source_call_id") or ""
    raw_out = attrs.get("output") if "output" in attrs else attrs.get("content")
    out_parts = _parse_v2_content_list(raw_out, "tool_result.output")
    if not out_parts and getattr(st, "tokens", None):
        toks = list(st.tokens)
        if all(0 <= t <= 255 for t in toks):
            out_parts = [AtifV2ContentPart(type="text", text=bytes(toks).decode("utf-8", errors="replace"))]
    if steps and steps[-1].actions:
        for act in steps[-1].actions:
            if not call_id or act.action_id == call_id:
                act.output.extend(out_parts)
                if attrs.get("errored") or attrs.get("error") is not None:
                    act.errored = True
                    act.error = copy.deepcopy(attrs.get("error"))
                return
    steps.append(
        AtifV2Step(
            step_id=len(steps) + 1,
            source=AtifSource.USER,
            content=out_parts,
            extensions={"com.maxq.v1": {"role": "tool_result", "tool_call_id": call_id}},
        )
    )


def _run_step_content(st: Any, role_val: str, attrs: Mapping[str, Any]) -> list[AtifV2ContentPart]:
    if isinstance(attrs.get("content"), list):
        return _parse_v2_content_list(attrs["content"], "step.content")
    parts: list[AtifV2ContentPart] = []
    if isinstance(attrs.get("reasoning_content"), str) and attrs["reasoning_content"]:
        parts.append(AtifV2ContentPart(type="reasoning", reasoning=AtifV2Reasoning(text=attrs["reasoning_content"])))
    text_val = attrs.get("content") if isinstance(attrs.get("content"), str) else attrs.get("message")
    if isinstance(text_val, str) and text_val:
        if role_val == "thinking":
            parts.append(AtifV2ContentPart(type="reasoning", reasoning=AtifV2Reasoning(text=text_val)))
        else:
            parts.append(AtifV2ContentPart(type="text", text=text_val))
    elif not parts and getattr(st, "tokens", None):
        toks = list(st.tokens)
        if all(0 <= t <= 255 for t in toks):
            decoded = bytes(toks).decode("utf-8", errors="replace")
            if role_val == "thinking":
                parts.append(AtifV2ContentPart(type="reasoning", reasoning=AtifV2Reasoning(text=decoded)))
            else:
                parts.append(AtifV2ContentPart(type="text", text=decoded))
    return parts


def _run_step_actions(st: Any, attrs: Mapping[str, Any]) -> list[AtifV2Action]:
    if isinstance(attrs.get("actions"), list):
        return [AtifV2Action.from_dict(a) for a in attrs["actions"]]
    actions: list[AtifV2Action] = []
    for idx, span in enumerate(getattr(st, "tool_calls", ()) or (), 1):
        name = getattr(span, "name", None) or "tool"
        cid = getattr(span, "call_id", None) or f"call-{idx}"
        actions.append(AtifV2Action(action_id=str(cid), name=str(name), arguments={}, executor="client"))
    return actions


def _tcg_session_to_v2_doc(sess: Mapping[str, Any]) -> AtifV2Document:
    run_id = _req_str(sess.get("run_id"), "tcg_session.run_id")
    items = _req_list(sess.get("items") or [], "tcg_session.items")
    calls = _req_list(sess.get("calls") or [], "tcg_session.calls")
    tags = [str(t) for t in (sess.get("eval_tags") or ())]
    model_name = tags[0] if tags else None
    steps: list[AtifV2Step] = []
    seen_inputs: set[int] = set()
    for call in calls:
        cm = _req_map(call, "tcg_session.call")
        for idx in _req_list(cm.get("input_items") or [], "tcg_session.call.input_items"):
            if idx in seen_inputs:
                continue
            seen_inputs.add(idx)
            it = _req_map(items[idx], f"tcg_session.items[{idx}]")
            role = it.get("role")
            if role in (_ROLE_SYSTEM, _ROLE_USER):
                src = AtifSource.SYSTEM if role == _ROLE_SYSTEM else AtifSource.USER
                steps.append(
                    AtifV2Step(
                        step_id=len(steps) + 1,
                        source=src,
                        trajectory_id=run_id,
                        session_id=run_id,
                        content=[AtifV2ContentPart(type="text", text=str(it.get("text", "")))],
                        timestamp=_ms_to_iso(int(it.get("ts_ms", 0))),
                    )
                )
            elif role == _ROLE_TOOL_RESULT and steps and steps[-1].actions:
                target_name = str(it.get("tool_name", ""))
                matched = next(
                    (a for a in steps[-1].actions if not a.output and (not target_name or a.name == target_name)),
                    steps[-1].actions[-1],
                )
                matched.output.append(AtifV2ContentPart(type="text", text=str(it.get("text", ""))))
                if it.get("is_error"):
                    matched.errored = True
        out_parts: list[AtifV2ContentPart] = []
        out_actions: list[AtifV2Action] = []
        for idx in _req_list(cm.get("output_items") or [], "tcg_session.call.output_items"):
            seen_inputs.add(idx)
            it = _req_map(items[idx], f"tcg_session.items[{idx}]")
            role = it.get("role")
            txt = str(it.get("text", ""))
            if role == _ROLE_THINKING:
                out_parts.append(AtifV2ContentPart(type="reasoning", reasoning=AtifV2Reasoning(text=txt)))
            elif role == _ROLE_ASSISTANT:
                out_parts.append(AtifV2ContentPart(type="text", text=txt))
            elif role == _ROLE_TOOL_CALL:
                aid = f"call-{len(steps) + 1}-{len(out_actions) + 1}"
                try:
                    args: Any = json.loads(txt)
                except json.JSONDecodeError:
                    args = txt
                out_actions.append(AtifV2Action(action_id=aid, name=str(it.get("tool_name", "tool")), arguments=args))
                out_parts.append(AtifV2ContentPart(type="action", action_id=aid))
        steps.append(
            AtifV2Step(
                step_id=len(steps) + 1,
                source=AtifSource.AGENT,
                trajectory_id=run_id,
                session_id=run_id,
                content=out_parts,
                actions=out_actions,
                timestamp=_ms_to_iso(int(cm.get("ts_ms", 0))),
                model_name=model_name,
            )
        )
    traj = AtifV2Trajectory(
        trajectory_id=run_id,
        session_id=run_id,
        agent=AtifAgent(name="maxq-tcg", version="1", model_name=model_name),
        steps=steps,
        tags=tags,
        reward=_opt_float(sess.get("reward"), "tcg_session.reward"),
    )
    return AtifV2Document(meta=AtifV2Meta(), trajectories=[traj])


def _ms_to_iso(ts_ms: int) -> str | None:
    if ts_ms <= 0:
        return None
    sec, ms = divmod(ts_ms, 1000)
    dt = datetime.datetime.fromtimestamp(sec, tz=datetime.timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S") + f".{ms:03d}Z"


def to_atif_v2_records(
    source: Any,
    *,
    document_type: str = "trajectories",
    preserve_raw: bool = False,
) -> list[dict[str, Any]]:
    """Convert an ATIF v2/v1 trajectory, `AtifV2Document`, MaxQ `RunRecord`, or TCG session to ATIF v2.0 records."""
    if isinstance(source, AtifV2Document):
        doc = source
    elif isinstance(source, AtifV2Trajectory):
        source.validate()
        doc = AtifV2Document(meta=AtifV2Meta(document_type=document_type), trajectories=[source])
    elif isinstance(source, AtifTrajectory):
        doc = upgrade_v1_to_v2(source)
    elif isinstance(source, (list, tuple)) and source and all(isinstance(x, AtifV2Trajectory) for x in source):
        for t in source:
            t.validate()
        doc = AtifV2Document(meta=AtifV2Meta(document_type=document_type), trajectories=list(source))
    elif hasattr(source, "run_id") and hasattr(source, "steps"):
        doc = _run_record_to_v2_doc(source, preserve_raw=preserve_raw)
    elif isinstance(source, Mapping) and "run_id" in source and "calls" in source and "items" in source:
        doc = _tcg_session_to_v2_doc(source)
    elif is_atif_v2(source):
        loaded = load_atif(source)
        assert isinstance(loaded, AtifV2Document)
        doc = loaded
    else:
        doc = upgrade_v1_to_v2(source)
    doc.validate()
    return doc.to_records(document_type=document_type, preserve_raw=preserve_raw)


def export_atif_v2_jsonl(
    source: Any,
    *,
    document_type: str = "trajectories",
    preserve_raw: bool = False,
) -> str:
    """Export an ATIF trajectory, `AtifV2Document`, MaxQ `RunRecord`, or TCG session to canonical ATIF-v2.0 NDJSON."""
    records = to_atif_v2_records(source, document_type=document_type, preserve_raw=preserve_raw)
    return "\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":"), allow_nan=False) for r in records) + "\n"


def _coerce(trajectory: Any) -> AtifTrajectory:
    if isinstance(trajectory, AtifTrajectory):
        return trajectory
    if isinstance(trajectory, str):
        return AtifTrajectory.from_json_str(trajectory)
    if isinstance(trajectory, Mapping):
        return AtifTrajectory.from_dict(trajectory)
    raise InvalidInputError(f"expected an ATIF trajectory, got {type(trajectory).__name__}")


def _timestamp_ms(value: str | None) -> int:
    text = (value or "").strip()
    if not text:
        return 0
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.datetime.fromisoformat(text)
    except ValueError as exc:
        raise InvalidInputError(f"invalid ATIF timestamp: {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=datetime.timezone.utc)
    return int(parsed.timestamp() * 1000)


def _arguments_text(arguments: Any) -> str:
    if isinstance(arguments, str):
        return arguments
    return json.dumps(arguments, separators=(",", ":"), ensure_ascii=False, sort_keys=True)


class _SessionBuilder:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []
        self.index: dict[tuple[int, str, bool, str], int] = {}

    def intern(self, role: int, tool_name: str, text: str, ts_ms: int, *, is_error: bool = False) -> int:
        key = (role, tool_name, is_error, text)
        if key not in self.index:
            self.index[key] = len(self.items)
            self.items.append(
                {"role": role, "tool_name": tool_name, "is_error": is_error, "ts_ms": ts_ms, "text": text}
            )
        return self.index[key]


def _trajectory_session(traj: AtifTrajectory) -> dict[str, Any]:
    builder = _SessionBuilder()
    context: list[int] = []
    calls: list[dict[str, Any]] = []
    tool_names: dict[str, str] = {}
    tags = set()
    if traj.agent.model_name:
        tags.add(traj.agent.model_name)
    for step in traj.steps:
        ts_ms = _timestamp_ms(step.timestamp)
        text = atif_message_to_plain_text(step.message)
        if step.source is not AtifSource.AGENT:
            role = _ROLE_SYSTEM if step.source is AtifSource.SYSTEM else _ROLE_USER
            context.append(builder.intern(role, "", text, ts_ms))
            continue
        if step.model_name:
            tags.add(step.model_name)
        outputs = []
        if step.reasoning_content:
            outputs.append(builder.intern(_ROLE_THINKING, "", step.reasoning_content, ts_ms))
        if text:
            outputs.append(builder.intern(_ROLE_ASSISTANT, "", text, ts_ms))
        for call in step.tool_calls:
            tool_names[call.tool_call_id] = call.function_name
            outputs.append(builder.intern(_ROLE_TOOL_CALL, call.function_name, _arguments_text(call.arguments), ts_ms))
        calls.append({"call_idx": len(calls), "ts_ms": ts_ms, "input_items": list(context), "output_items": outputs})
        context.extend(outputs)
        for result in step.observations:
            name = tool_names.get(result.source_call_id or "", "")
            content = atif_message_to_plain_text(result.content)
            context.append(builder.intern(_ROLE_TOOL_RESULT, name, content, ts_ms))
    return {
        "run_id": _stable_rid(traj.session_id),
        "parent_run_id": None,
        "parent_call_idx": None,
        "eval_tags": sorted(tags),
        "eval_passed": None,
        "reward": traj.reward,
        "items": builder.items,
        "calls": calls,
    }


def _v2_trajectory_session(traj: AtifV2Trajectory, blobs: Mapping[str, bytes] | None = None) -> dict[str, Any]:
    builder = _SessionBuilder()
    context: list[int] = []
    calls: list[dict[str, Any]] = []
    tags = set(traj.tags)
    if traj.agent.model_name:
        tags.add(traj.agent.model_name)
    for step in traj.steps:
        ts_ms = _timestamp_ms(step.effective_timestamp())
        if step.compaction is not None:
            comp_label = step.compaction.summary or json.dumps(
                step.compaction.to_dict(), separators=(",", ":"), sort_keys=True
            )
            if step.compaction.boundary in ("replace", "truncate"):
                context = []
            context.append(builder.intern(_ROLE_SYSTEM, "compaction", comp_label, ts_ms))
            if step.source is not AtifSource.AGENT and not step.actions:
                continue
        if step.source is not AtifSource.AGENT:
            role = _ROLE_SYSTEM if step.source is AtifSource.SYSTEM else _ROLE_USER
            text = step.plain_text(blobs=blobs)
            context.append(builder.intern(role, "", text, ts_ms))
            continue
        if step.model_name:
            tags.add(step.model_name)
        outputs: list[int] = []
        actions_by_id = {a.action_id: a for a in step.actions}
        emitted_actions: set[str] = set()
        text_buf: list[str] = []

        def _flush_text() -> None:
            if text_buf:
                outputs.append(builder.intern(_ROLE_ASSISTANT, "", "\n".join(text_buf), ts_ms))
                text_buf.clear()

        for part in step.content:
            if part.reasoning is not None:
                _flush_text()
                if part.reasoning.text:
                    outputs.append(builder.intern(_ROLE_THINKING, "", part.reasoning.text, ts_ms))
            elif part.type == "action" and part.action_id and part.action_id in actions_by_id:
                _flush_text()
                act = actions_by_id[part.action_id]
                emitted_actions.add(act.action_id)
                outputs.append(builder.intern(_ROLE_TOOL_CALL, act.name, _arguments_text(act.arguments), ts_ms))
            else:
                flat = atif_v2_content_to_plain_text([part], blobs=blobs)
                if flat:
                    text_buf.append(flat)
        _flush_text()
        for act in step.actions:
            if act.action_id not in emitted_actions:
                outputs.append(builder.intern(_ROLE_TOOL_CALL, act.name, _arguments_text(act.arguments), ts_ms))
        calls.append({"call_idx": len(calls), "ts_ms": ts_ms, "input_items": list(context), "output_items": outputs})
        context.extend(outputs)
        for act in step.actions:
            if not act.output and not act.is_error:
                continue
            out_ts = _timestamp_ms(act.end_time) if act.end_time else ts_ms
            out_text = atif_v2_content_to_plain_text(act.output, blobs=blobs)
            if not out_text and act.error is not None:
                out_text = (
                    act.error
                    if isinstance(act.error, str)
                    else json.dumps(act.error, separators=(",", ":"), sort_keys=True)
                )
            context.append(builder.intern(_ROLE_TOOL_RESULT, act.name, out_text, out_ts, is_error=act.is_error))
    return {
        "run_id": _stable_rid(traj.trajectory_id),
        "parent_run_id": None,
        "parent_call_idx": None,
        "eval_tags": sorted(tags),
        "eval_passed": None,
        "reward": traj.reward,
        "items": builder.items,
        "calls": calls,
    }


def _subagent_parents(trajectories: Sequence[AtifTrajectory]) -> dict[str, tuple[str, int]]:
    parents: dict[str, tuple[str, int]] = {}
    for traj in trajectories:
        call_idx = -1
        for step in traj.steps:
            if step.source is AtifSource.AGENT:
                call_idx += 1
            for result in step.observations:
                for child in result.subagent_session_ids:
                    parents.setdefault(child, (traj.session_id, max(call_idx, 0)))
    return parents


def _v2_subagent_parents(trajectories: Sequence[AtifV2Trajectory]) -> dict[str, tuple[str, int]]:
    parents: dict[str, tuple[str, int]] = {}
    step_to_call: dict[tuple[str, int], int] = {}
    action_to_call: dict[tuple[str, str], int] = {}
    for traj in trajectories:
        call_idx = -1
        for step in traj.steps:
            if step.source is AtifSource.AGENT:
                call_idx += 1
            eff_call = max(call_idx, 0)
            step_to_call[(traj.trajectory_id, step.step_id)] = eff_call
            for act in step.actions:
                action_to_call[(traj.trajectory_id, act.action_id)] = eff_call
                if act.subagent_trajectory_id:
                    parents.setdefault(act.subagent_trajectory_id, (traj.trajectory_id, eff_call))
                v1_refs = (act.extensions.get(ATIF_V1_COMPAT_EXT) or {}).get("subagent_trajectory_ref") or []
                for ref in v1_refs:
                    if isinstance(ref, Mapping) and isinstance(ref.get("session_id"), str):
                        parents.setdefault(ref["session_id"], (traj.trajectory_id, eff_call))
    for traj in trajectories:
        if traj.parent_trajectory_id and traj.trajectory_id not in parents:
            pcall = 0
            if traj.parent_action_id and (traj.parent_trajectory_id, traj.parent_action_id) in action_to_call:
                pcall = action_to_call[(traj.parent_trajectory_id, traj.parent_action_id)]
            elif traj.parent_step_id is not None and (traj.parent_trajectory_id, traj.parent_step_id) in step_to_call:
                pcall = step_to_call[(traj.parent_trajectory_id, traj.parent_step_id)]
            parents[traj.trajectory_id] = (traj.parent_trajectory_id, pcall)
    return parents


def atif_to_tcg_sessions(trajectories: Any) -> list[dict[str, Any]]:
    """Convert ATIF v1.x or ATIF v2.0 trajectories (objects, dicts, JSON/NDJSON, archives) to `tcg_ingest` sessions.

    Trajectories without an agent step produce no session. Session run ids derive from `session_id` (v1) or
    `trajectory_id` (v2), so importing the same trajectory twice addresses the same run.
    """
    if not isinstance(trajectories, (list, tuple)):
        trajectories = [trajectories]
    v1_parsed: list[AtifTrajectory] = []
    v2_parsed: list[tuple[AtifV2Trajectory, Mapping[str, bytes] | None]] = []
    ordered: list[tuple[str, int]] = []
    for item in trajectories:
        if is_atif_v2(item):
            loaded = load_atif(item)
            assert isinstance(loaded, AtifV2Document)
            loaded.validate()
            for traj in loaded.trajectories:
                ordered.append(("v2", len(v2_parsed)))
                v2_parsed.append((traj, loaded.blobs))
        else:
            traj1 = _coerce(item)
            traj1.validate()
            ordered.append(("v1", len(v1_parsed)))
            v1_parsed.append(traj1)
    parents = _subagent_parents(v1_parsed)
    v2_parents = _v2_subagent_parents([t for t, _ in v2_parsed])
    for child, link in v2_parents.items():
        parents.setdefault(child, link)
    sessions: list[dict[str, Any]] = []
    for kind, idx in ordered:
        if kind == "v1":
            traj1 = v1_parsed[idx]
            session = _trajectory_session(traj1)
            key_id = traj1.session_id
        else:
            traj2, blobs = v2_parsed[idx]
            session = _v2_trajectory_session(traj2, blobs)
            key_id = traj2.trajectory_id
        if not session["calls"]:
            continue
        link = parents.get(key_id)
        if link is not None:
            session["parent_run_id"] = _stable_rid(link[0])
            session["parent_call_idx"] = link[1]
        sessions.append(session)
    return sessions
