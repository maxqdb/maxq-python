"""Pinned history batches, checked step snapshots and deterministic sampling without replacement."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import tempfile
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from ._records import RecordClient, _check_history_ids, _history_batch
from ._training_import import import_sample as import_sample
from .errors import CorruptionError, IntegrityError, InvalidInputError, _chk
from .mqtr import DEFAULT_GRPO_EPS, MqtrV3Batch, TrainingBatch, decode_mqtr
from .types import StepRole, TokenizerSpec, format_run_id, parse_run_id_u128

_HEX64 = re.compile(r"[0-9a-f]{64}")
_PLAN_SOURCES = frozenset(("history", "select", "search", "query"))


def _canonical(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _history_part(run_id: str) -> str:
    return str((parse_run_id_u128(run_id) >> 32) & 0xFFFFFFFF)


def _check_history_cursor(rank: int, world_size: int, start_batch: int, size: int) -> None:
    _chk(type(rank) is int and type(world_size) is int and 0 <= rank < world_size, "invalid shard")
    _chk(type(start_batch) is int and 0 <= start_batch <= size, "invalid start_batch")


@dataclass(frozen=True, slots=True)
class HistoryTrainingPlan:
    """Source-pinned requests, not training data or authorization. Create with db.history_training_plan."""

    prefix: str
    run_ids: tuple[str, ...]
    history_tokens: tuple[int, ...]
    history_seals: Mapping[str, str]
    runs_per_batch: int
    max_tokens_per_batch: int
    tokenizer: TokenizerSpec | None
    plan_id: str = field(init=False)
    _offsets: tuple[int, ...] = field(init=False, repr=False)

    @staticmethod
    def _check_options(prefix: str, max_tokens_per_batch: int, tokenizer: TokenizerSpec | None) -> None:
        _chk(type(prefix) is str and bool(prefix), "expected a history prefix")
        if tokenizer is not None:
            _chk(type(tokenizer) is TokenizerSpec, "expected a TokenizerSpec")
            # Plan serialization must not coerce the pinned spec, even after namedtuple replacement.
            _chk(type(tokenizer.vocab_size) is int and 0 <= tokenizer.vocab_size <= 0xFFFFFFFF, "invalid vocab_size")
            _chk(
                type(tokenizer.name) is str and tokenizer.name and not re.search(r"[\ud800-\udfff]", tokenizer.name),
                "invalid tokenizer name",
            )
            digest = tokenizer.tokenizer_hash
            template = tokenizer.chat_template_hash
            _chk(type(digest) is bytes and len(digest) == 32, "invalid tokenizer hash")
            _chk(template is None or (type(template) is bytes and len(template) == 32), "invalid chat template hash")
        _chk(
            type(max_tokens_per_batch) is int and 0 < max_tokens_per_batch <= 0xFFFFFFFF, "invalid max_tokens_per_batch"
        )

    def __post_init__(self):
        self._check_options(self.prefix, self.max_tokens_per_batch, self.tokenizer)
        _chk(type(self.runs_per_batch) is int and self.runs_per_batch > 0, "invalid runs_per_batch")
        _chk(type(self.run_ids) is tuple and type(self.history_tokens) is tuple, "expected immutable history rows")
        _check_history_ids(self.run_ids)
        seals = self.history_seals
        _chk(
            isinstance(seals, Mapping)
            and seals.keys() == {_history_part(rid) for rid in self.run_ids}
            and all(type(s) is str and re.fullmatch("[0-9a-f]{64}", s) for s in seals.values()),
            "invalid history seals",
            IntegrityError,
        )
        object.__setattr__(self, "history_seals", MappingProxyType(dict(seals)))
        _chk(len(self.history_tokens) == len(self.run_ids), "incomplete history token counts", IntegrityError)
        offsets = [0]
        used = 0
        for i, count in enumerate(self.history_tokens):
            _chk(type(count) is int and count >= 0, "invalid history token count", IntegrityError)
            if count > self.max_tokens_per_batch:
                raise InvalidInputError("history run exceeds max_tokens_per_batch", code="HISTORY_RUN_TOO_LARGE")
            if i - offsets[-1] == self.runs_per_batch or used + count > self.max_tokens_per_batch:
                offsets.append(i)
                used = 0
            used += count
        if self.run_ids:
            offsets.append(len(self.run_ids))
        object.__setattr__(self, "_offsets", tuple(offsets))
        object.__setattr__(self, "plan_id", hashlib.sha256(self.dumps()).hexdigest())

    @property
    def batch_count(self) -> int:
        return len(self._offsets) - 1

    def _metadata(self) -> dict:
        return {
            "format": "history-training-v1",
            "prefix": self.prefix,
            "run_ids": self.run_ids,
            "history_tokens": self.history_tokens,
            "history_seals": dict(self.history_seals),
            "runs_per_batch": self.runs_per_batch,
            "max_tokens_per_batch": self.max_tokens_per_batch,
            "tokenizer": self.tokenizer.to_wire_dict() if self.tokenizer else None,
        }

    def dumps(self) -> bytes:
        """Canonical v1 metadata. The format version fixes batching and rank assignment rules."""
        return _canonical(self._metadata())

    @classmethod
    def loads(cls, blob: bytes, *, expected_id: str) -> HistoryTrainingPlan:
        """Verify against a trusted plan ID before interpreting the requests."""
        _chk(
            type(blob) is bytes and hashlib.sha256(blob).hexdigest() == expected_id,
            "unexpected plan ID",
            IntegrityError,
        )
        try:
            data = json.loads(blob)
            _chk(data.pop("format") == "history-training-v1", "unknown history plan format", CorruptionError)
            if data["tokenizer"] is not None:
                data["tokenizer"] = TokenizerSpec.from_wire_dict(data["tokenizer"])
            data["run_ids"] = tuple(data["run_ids"])
            data["history_tokens"] = tuple(data["history_tokens"])
            plan = cls(**data)
        except (AttributeError, KeyError, TypeError, ValueError, InvalidInputError) as exc:
            raise CorruptionError("invalid history plan") from exc
        _chk(plan.plan_id == expected_id, "noncanonical history plan", CorruptionError)
        return plan

    def batches(
        self, client: RecordClient, *, rank: int = 0, world_size: int = 1, start_batch: int = 0
    ) -> Iterator[tuple[int, TrainingBatch]]:
        """Replay assigned global ordinals at or after start_batch, without reselecting."""
        size = self.batch_count
        _check_history_cursor(rank, world_size, start_batch, size)
        first = start_batch + (rank - start_batch) % world_size
        tokenizer = self.tokenizer
        for i in range(first, size, world_size):
            start, end = self._offsets[i : i + 2]
            ids = list(self.run_ids[start:end])
            seals = {part: self.history_seals[part] for part in map(_history_part, ids)}
            batch = _history_batch(client, self.prefix, ids, tokenizer, history_seals=seals)
            tokenizer = batch.tokenizer
            for j, count in enumerate(self.history_tokens[start:end]):
                actual = batch.cu_seqlens[j + 1] - batch.cu_seqlens[j]
                _chk(actual == count, "history export run length differs from plan", IntegrityError)
            yield i, batch


@dataclass(frozen=True, slots=True)
class HistoryTrainingCollection:
    """Ordered, namespace-local requests on one client. Create with db.history_training_collection."""

    plans: tuple[HistoryTrainingPlan, ...]
    plan_id: str = field(init=False)

    @staticmethod
    def _check_prefixes(prefixes: tuple[str, ...]) -> None:
        _chk(bool(prefixes), "expected at least one history prefix")
        for prefix in prefixes:
            _chk(
                type(prefix) is str
                and prefix == prefix.strip()
                and not re.search(r"[\\\x00-\x1f\x7f\ud800-\udfff]", prefix)
                and all(
                    part not in ("", ".", "..") and not part.startswith(".maxq-tmp-") for part in prefix.split("/")
                ),
                "expected a canonical history prefix",
            )
        _chk(len(set(prefixes)) == len(prefixes), "duplicate history prefix")

    def __post_init__(self):
        _chk(type(self.plans) is tuple and all(type(p) is HistoryTrainingPlan for p in self.plans), "invalid plans")
        self._check_prefixes(tuple(p.prefix for p in self.plans))
        first = self.plans[0]
        for plan in self.plans[1:]:
            _chk(
                plan.runs_per_batch == first.runs_per_batch
                and plan.max_tokens_per_batch == first.max_tokens_per_batch
                and plan.tokenizer == first.tokenizer,
                "inconsistent history plan options",
            )
        object.__setattr__(self, "plan_id", hashlib.sha256(self.dumps()).hexdigest())

    @property
    def batch_count(self) -> int:
        return sum(p.batch_count for p in self.plans)

    def dumps(self) -> bytes:
        """Canonical v1 metadata, including empty plans in their original positions."""
        return _canonical(
            {
                "format": "history-training-collection-v1",
                "plans": [{"plan_id": p.plan_id, "plan": p._metadata()} for p in self.plans],
            }
        )

    @classmethod
    def loads(cls, blob: bytes, *, expected_id: str) -> HistoryTrainingCollection:
        """Check the external collection ID before decoding and validating each child plan."""
        _chk(
            type(blob) is bytes and type(expected_id) is str and hashlib.sha256(blob).hexdigest() == expected_id,
            "unexpected collection ID",
            IntegrityError,
        )
        try:
            data = json.loads(blob)
            _chk(
                data["format"] == "history-training-collection-v1", "unknown history collection format", CorruptionError
            )
            collection = cls(
                tuple(HistoryTrainingPlan.loads(_canonical(p["plan"]), expected_id=p["plan_id"]) for p in data["plans"])
            )
        except (KeyError, TypeError, ValueError, InvalidInputError) as exc:
            raise CorruptionError("invalid history collection") from exc
        _chk(collection.plan_id == expected_id, "noncanonical history collection", CorruptionError)
        return collection

    def batches(
        self, client: RecordClient, *, rank: int = 0, world_size: int = 1, start_batch: int = 0
    ) -> Iterator[tuple[int, str, TrainingBatch]]:
        """Yield (global ordinal, prefix, checked batch) without querying or fetching skipped ordinals."""
        _check_history_cursor(rank, world_size, start_batch, self.batch_count)
        base = 0
        tokenizer = self.plans[0].tokenizer
        for plan in self.plans:
            if base + plan.batch_count > start_batch:
                # local + base must belong to the requested global rank.
                local_rank = (rank - base) % world_size
                start = max(0, start_batch - base)
                for i, batch in plan.batches(client, rank=local_rank, world_size=world_size, start_batch=start):
                    _chk(
                        tokenizer is None or batch.tokenizer == tokenizer,
                        "history export tokenizer changed",
                        IntegrityError,
                    )
                    tokenizer = batch.tokenizer
                    yield base + i, plan.prefix, batch
            base += plan.batch_count


def _check_ordered_run_ids(run_ids: tuple[str, ...]) -> None:
    seen = set()
    for rid in run_ids:
        _chk(type(rid) is str and format_run_id(rid) == rid, "invalid run id", IntegrityError)
        _chk(rid not in seen, "duplicate run id in training plan", IntegrityError)
        seen.add(rid)


def _pack_run_offsets(run_tokens: tuple[int, ...], runs_per_batch: int, max_tokens_per_batch: int) -> tuple[int, ...]:
    offsets = [0]
    used = 0
    for i, count in enumerate(run_tokens):
        _chk(type(count) is int and count >= 0, "invalid run token count", IntegrityError)
        if count > max_tokens_per_batch:
            raise InvalidInputError("run exceeds max_tokens_per_batch", code="PLAN_RUN_TOO_LARGE")
        if i - offsets[-1] == runs_per_batch or used + count > max_tokens_per_batch:
            offsets.append(i)
            used = 0
        used += count
    if run_tokens:
        offsets.append(len(run_tokens))
    return tuple(offsets)


@dataclass(frozen=True, slots=True)
class TrainingPlan:
    """Unified cryptographic training plan across history, s3_select, s3_search, and bulk queries."""

    prefix: str
    source: str
    run_ids: tuple[str, ...]
    run_tokens: tuple[int, ...]
    runs_per_batch: int
    max_tokens_per_batch: int
    tokenizer: TokenizerSpec | None
    manifest_epoch: int | None = None
    manifest_seal: str | None = None
    run_seals: tuple[str, ...] = ()
    history_seals: Mapping[str, str] | None = None
    advantage: str = "grpo"
    grpo_eps: float = DEFAULT_GRPO_EPS
    block_size: int = 128
    plan_id: str = field(init=False)
    batches: tuple[tuple[str, ...], ...] = field(init=False)
    _offsets: tuple[int, ...] = field(init=False, repr=False)
    _history_plan: HistoryTrainingPlan | None = field(init=False, repr=False)

    def __post_init__(self):
        _chk(self.source in _PLAN_SOURCES, "invalid training plan source")
        HistoryTrainingPlan._check_options(self.prefix, self.max_tokens_per_batch, self.tokenizer)
        _chk(type(self.runs_per_batch) is int and self.runs_per_batch > 0, "invalid runs_per_batch")
        _chk(type(self.run_ids) is tuple and type(self.run_tokens) is tuple, "expected immutable plan rows")
        _chk(len(self.run_tokens) == len(self.run_ids), "incomplete run token counts", IntegrityError)
        if self.source == "history":
            _chk(
                self.manifest_epoch is None and self.manifest_seal is None and not self.run_seals,
                "unexpected bulk fields on history plan",
                IntegrityError,
            )
            hp = HistoryTrainingPlan(
                prefix=self.prefix,
                run_ids=self.run_ids,
                history_tokens=self.run_tokens,
                history_seals=self.history_seals,
                runs_per_batch=self.runs_per_batch,
                max_tokens_per_batch=self.max_tokens_per_batch,
                tokenizer=self.tokenizer,
            )
            object.__setattr__(self, "history_seals", hp.history_seals)
            object.__setattr__(self, "_history_plan", hp)
            offsets = hp._offsets
        else:
            _chk(self.history_seals is None, "unexpected history_seals on bulk plan", IntegrityError)
            _check_ordered_run_ids(self.run_ids)
            _chk(
                type(self.manifest_epoch) is int and self.manifest_epoch >= 0,
                "invalid manifest_epoch",
                IntegrityError,
            )
            _chk(
                type(self.manifest_seal) is str and bool(_HEX64.fullmatch(self.manifest_seal)),
                "invalid manifest_seal",
                IntegrityError,
            )
            _chk(
                type(self.run_seals) is tuple
                and len(self.run_seals) == len(self.run_ids)
                and all(type(s) is str and bool(_HEX64.fullmatch(s)) for s in self.run_seals),
                "invalid run_seals",
                IntegrityError,
            )
            _chk(type(self.advantage) is str and bool(self.advantage), "invalid advantage")
            _chk(
                isinstance(self.grpo_eps, (int, float))
                and type(self.grpo_eps) is not bool
                and math.isfinite(self.grpo_eps)
                and self.grpo_eps > 0,
                "invalid grpo_eps",
            )
            _chk(type(self.block_size) is int and 0 < self.block_size <= 0xFFFF, "invalid block_size")
            object.__setattr__(self, "_history_plan", None)
            offsets = _pack_run_offsets(self.run_tokens, self.runs_per_batch, self.max_tokens_per_batch)
        packed = tuple(self.run_ids[offsets[i] : offsets[i + 1]] for i in range(len(offsets) - 1))
        object.__setattr__(self, "_offsets", offsets)
        object.__setattr__(self, "batches", packed)
        object.__setattr__(self, "plan_id", hashlib.sha256(self.dumps()).hexdigest())

    @classmethod
    def from_history(cls, plan: HistoryTrainingPlan) -> TrainingPlan:
        _chk(isinstance(plan, HistoryTrainingPlan), "expected a HistoryTrainingPlan")
        return cls(
            prefix=plan.prefix,
            source="history",
            run_ids=plan.run_ids,
            run_tokens=plan.history_tokens,
            runs_per_batch=plan.runs_per_batch,
            max_tokens_per_batch=plan.max_tokens_per_batch,
            tokenizer=plan.tokenizer,
            history_seals=plan.history_seals,
        )

    @property
    def batch_count(self) -> int:
        return len(self.batches)

    @property
    def total_tokens(self) -> int:
        return sum(self.run_tokens)

    @property
    def history_plan(self) -> HistoryTrainingPlan | None:
        return self._history_plan

    def batch_seals(self, index: int) -> tuple[str, ...]:
        start, end = self._offsets[index : index + 2]
        return self.run_seals[start:end]

    def batch_tokens(self, index: int) -> tuple[int, ...]:
        start, end = self._offsets[index : index + 2]
        return self.run_tokens[start:end]

    def _metadata(self) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "format": "training-plan-v1",
            "prefix": self.prefix,
            "source": self.source,
            "run_ids": self.run_ids,
            "run_tokens": self.run_tokens,
            "batches": self.batches,
            "runs_per_batch": self.runs_per_batch,
            "max_tokens_per_batch": self.max_tokens_per_batch,
            "tokenizer": self.tokenizer.to_wire_dict() if self.tokenizer else None,
        }
        if self.source == "history":
            meta["history_seals"] = dict(self.history_seals or {})
        else:
            meta["manifest_epoch"] = self.manifest_epoch
            meta["manifest_seal"] = self.manifest_seal
            meta["run_seals"] = self.run_seals
            meta["advantage"] = self.advantage
            meta["grpo_eps"] = self.grpo_eps
            meta["block_size"] = self.block_size
        return meta

    def dumps(self) -> bytes:
        return _canonical(self._metadata())

    @classmethod
    def loads(cls, blob: bytes, expected_id: str) -> TrainingPlan:
        """Verify against a trusted SHA-256 plan_id before interpreting any field."""
        _chk(
            type(blob) is bytes and type(expected_id) is str and hashlib.sha256(blob).hexdigest() == expected_id,
            "unexpected plan ID",
            IntegrityError,
        )
        try:
            data = json.loads(blob)
            _chk(data.pop("format") == "training-plan-v1", "unknown training plan format", CorruptionError)
            stored_batches = tuple(tuple(b) for b in data.pop("batches"))
            if data["tokenizer"] is not None:
                data["tokenizer"] = TokenizerSpec.from_wire_dict(data["tokenizer"])
            data["run_ids"] = tuple(data["run_ids"])
            data["run_tokens"] = tuple(data["run_tokens"])
            if "run_seals" in data:
                data["run_seals"] = tuple(data["run_seals"])
            plan = cls(**data)
        except (AttributeError, KeyError, TypeError, ValueError, InvalidInputError) as exc:
            raise CorruptionError("invalid training plan") from exc
        _chk(plan.batches == stored_batches, "training plan batch mismatch", CorruptionError)
        _chk(plan.plan_id == expected_id, "noncanonical training plan", CorruptionError)
        return plan

    def save(self, path: str | os.PathLike[str]) -> str:
        """Atomically persist the canonical training plan and return its SHA-256 plan_id."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        blob = self.dumps()
        fd, tmp_name = tempfile.mkstemp(prefix=".maxq-plan-", dir=str(dest.parent))
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(blob)
            os.replace(tmp_name, dest)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return self.plan_id

    @classmethod
    def load(cls, path: str | os.PathLike[str], expected_id: str) -> TrainingPlan:
        """Load and cryptographically verify a saved training plan against expected_id."""
        return cls.loads(Path(path).read_bytes(), expected_id=expected_id)

    def iter_batches(
        self,
        client: Any,
        *,
        rank: int = 0,
        world_size: int = 1,
        start_batch: int = 0,
    ) -> Iterator[tuple[int, TrainingBatch | MqtrV3Batch]]:
        """Yield verified (ordinal, batch) pairs in exact deterministic plan order."""
        size = self.batch_count
        _check_history_cursor(rank, world_size, start_batch, size)
        if self.source == "history":
            assert self._history_plan is not None
            yield from self._history_plan.batches(client, rank=rank, world_size=world_size, start_batch=start_batch)
            return
        first = start_batch + (rank - start_batch) % world_size
        for i in range(first, size, world_size):
            ids = list(self.batches[i])
            seals = list(self.batch_seals(i))
            expected_tokens = sum(self.batch_tokens(i))
            batch = client.s3_pack_tree(
                self.prefix,
                run_ids=ids,
                advantage=self.advantage,
                eps=self.grpo_eps,
                tokenizer=self.tokenizer,
                mqtr_v3=True,
                block_size=self.block_size,
                expected_run_seals=seals,
            )
            _chk(isinstance(batch, MqtrV3Batch), "expected MQTR v3 batch", IntegrityError)
            _chk(list(batch.run_ids) == ids, "exported batch run_ids differ from plan", IntegrityError)
            _chk(
                self.tokenizer is None or batch.tokenizer == self.tokenizer,
                "exported batch tokenizer differs from plan",
                IntegrityError,
            )
            _chk(batch.flat_tokens == expected_tokens, "exported batch token count differs from plan", IntegrityError)
            yield i, batch


@dataclass(frozen=True)
class Step:
    """One training target. All buffers alias the checked batch. Treat them as read-only."""

    run_id: str
    revision: int
    index: int
    role: StepRole | int
    attributes: dict[str, Any]
    tags: dict[str, Any]
    step_reward: float | None
    prompt_ids: memoryview
    input_ids: memoryview
    loss_mask: memoryview
    logprobs: memoryview
    has_logprobs: memoryview
    rewards: memoryview
    advantages: memoryview

    @property
    def key(self):
        return self.run_id, self.index

    @property
    def reward(self):
        return self.rewards[0]


class Snapshot:
    """Frozen projection of one record selection. No listing, network or re-ranking on subsequent epochs."""

    def __init__(self, raw, selection):
        data = memoryview(raw).cast("B")
        _chk(len(data) >= 48 and data[-40:-32] == b"MQSI\x01\0\0\0", "missing step index v1", CorruptionError)
        digest = hashlib.sha256(data[:-32]).digest()
        _chk(digest == data[-32:], "step snapshot checksum mismatch", CorruptionError)
        size = struct.unpack_from("<Q", data, len(data) - 48)[0]
        _chk(size < len(data) - 48, "invalid index offset", CorruptionError)
        self.batch = batch = decode_mqtr(data[:size], verify_checksum=True)
        self._raw = data
        self._selection = _canonical(selection)
        self.snapshot_id = hashlib.sha256(self._selection + digest).hexdigest()
        self._steps = []
        try:
            runs = json.loads(bytes(data[size:-48]))
            _chk(len(set(batch.run_ids)) == len(runs) == batch.batch_size, "invalid snapshot runs", CorruptionError)
            for i, run in enumerate(runs):
                _chk(run["run_id"] == batch.run_ids[i], "step index run mismatch", CorruptionError)
                at = batch.cu_seqlens[i]
                for j, st in enumerate(run["steps"]):
                    end = at + st["length"]
                    _chk(end >= at, "invalid step length", CorruptionError)
                    self._steps.append((i, j, run, st, at, end))
                    at = end
                _chk(at == batch.cu_seqlens[i + 1], "step index token mismatch", CorruptionError)
        except (KeyError, ValueError, TypeError) as exc:
            raise CorruptionError("invalid step index") from exc

    def __reduce__(self):
        # Spawn workers cannot pickle memoryviews. Each process re-verifies its own copy.
        return Snapshot, (bytearray(self._raw), self.selection)

    def write(self, path, *, layout="aligned", decode=None, columnar=None):
        """Publish checked snapshot bytes and trainer rows in a new directory."""
        from ._training_files import write

        return write(self, path, layout, decode, columnar)

    @classmethod
    def open(cls, path, *, expected_id=None):
        """Check all file hashes and map the batch privately, with no server or credentials."""
        from ._training_files import load

        return load(path, expected_id)

    @property
    def selection(self):
        return json.loads(self._selection)

    def __len__(self):
        return len(self._steps)

    def __getitem__(self, pos: int) -> Step:
        i, j, run, st, a, b = self._steps[pos]
        batch = self.batch
        return Step(
            run["run_id"],
            run["revision"],
            j,
            StepRole.from_wire(st["role"]),
            st["attributes"],
            run["tags"],
            st["reward"],
            batch.input_ids[batch.cu_seqlens[i] : a],
            batch.input_ids[a:b],
            batch.loss_mask[a:b],
            batch.logprobs[a:b],
            batch.has_logprobs[a:b],
            batch.rewards[i : i + 1],
            batch.advantages[i : i + 1],
        )

    def epoch(
        self,
        seed: int,
        *,
        epoch: int = 0,
        rank: int = 0,
        world_size: int = 1,
        select: Callable[[Step], bool] | None = None,
        priority: Callable[[Step], float] | None = None,
        resume: dict | None = None,
    ) -> Epoch:
        """Descending priority, seeded ties. Shard the global permutation, never shuffle independent shards."""
        _chk(type(seed) is int and type(epoch) is int and epoch >= 0, "invalid seed or epoch")
        _chk(type(rank) is int and type(world_size) is int and 0 <= rank < world_size, "invalid shard")
        salt = _canonical(["step-order-v1", seed, epoch])
        keys = []
        for i in range(len(self)):
            step = self[i] if select is not None or priority is not None else None
            if select is not None and not select(step):
                continue
            weight = priority(step) if priority is not None else 0
            _chk(isinstance(weight, (float, int)) and math.isfinite(weight), "non-finite priority")
            keys.append((-weight, hashlib.sha256(salt + struct.pack("<Q", i)).digest(), i))
        order = [i for _, _, i in sorted(keys)]
        signature = [self.snapshot_id, seed, epoch, rank, world_size, order]
        return Epoch(self, order[rank::world_size], hashlib.sha256(_canonical(signature)).hexdigest(), resume)


class Epoch(Iterator[Step]):
    """A checkpoint points to the next target. Persist it with the model after successful consumption."""

    def __init__(self, snapshot, order, signature, resume):
        self.snapshot = snapshot
        self._order = order
        self._signature = signature
        self._pos = 0
        if resume is not None:
            _chk(resume.get("order") == signature, "checkpoint is for a different epoch, selection or shard")
            pos = resume.get("position")
            _chk(type(pos) is int and 0 <= pos <= len(order), "invalid checkpoint position")
            self._pos = pos

    def dataset(self, layout="torch", *, decode=None):
        """Read the remaining epoch as a map-style dataset, independently of the iterator's cursor."""
        from ._samples import Samples

        return Samples(self, layout, decode)

    def checkpoint(self):
        return {"order": self._signature, "position": self._pos}

    def __next__(self):
        if self._pos == len(self._order):
            raise StopIteration
        step = self.snapshot[self._order[self._pos]]
        self._pos += 1
        return step


class PolicyRound:
    """One policy version, synchronous durable writes and one trainer invocation. Not thread-safe."""

    def __init__(self, client, prefix, *, model_id, tokenizer, policy_version, dataset="rollout"):
        from .session import new_run_id

        _chk(isinstance(policy_version, str) and policy_version, "expected nonempty policy version")
        self.client = client
        self.prefix = prefix
        self.model_id = model_id
        self.tokenizer = tokenizer
        self.policy_version = policy_version
        self.dataset = dataset
        self.round_id = new_run_id()
        self._ids = []
        self._started = False
        self._receipt = None

    def record(self, steps, *, reward, policy_version, tags=None, run_id=None):
        """Returns only after the closed record is acknowledged. Supply a stable run_id for write retries."""
        _chk(not self._started, "round is sealed")
        _chk(policy_version == self.policy_version, "stale rollout")
        _chk(steps and math.isfinite(reward), "expected a nonempty rollout and finite reward")
        metadata = dict(tags or {}, policy_version=policy_version, training_round=self.round_id, logged_ids=True)
        run = self.client.create_run(
            self.prefix,
            self.model_id,
            self.tokenizer,
            tags=metadata,
            initial_steps=steps,
            run_id=run_id,
            dataset=self.dataset,
            total_reward=reward,
            status="Succeeded",
        )
        if run.run_id not in self._ids:
            self._ids.append(run.run_id)
        return run

    def train(self, trainer, *, next_policy, seed, select=None, priority=None):
        """Call trainer(epoch) once. It must consume all targets and commit the model before returning."""
        _chk(not self._started and self._ids, "round empty or already started")
        _chk(
            isinstance(next_policy, str) and next_policy and next_policy != self.policy_version, "expected a new policy"
        )
        snapshot = self.client.training_snapshot(
            self.prefix,
            tokenizer=self.tokenizer,
            run_ids=self._ids,
            dataset=self.dataset,
            model_id=self.model_id,
            status="Succeeded",
            tags=dict(training_round=self.round_id, policy_version=self.policy_version),
        )
        _chk(snapshot.batch.run_ids == self._ids, "missing or stale rollout")
        epoch = snapshot.epoch(seed, select=select, priority=priority)
        _chk(epoch._order, "no training targets")
        self._started = True
        result = trainer(epoch)
        _chk(epoch._pos == len(epoch._order), "trainer did not consume the full epoch")
        self._receipt = dict(
            training_round=self.round_id,
            policy_version=self.policy_version,
            next_policy=next_policy,
            snapshot=snapshot.snapshot_id,
            seed=str(seed),
            run_ids=self._ids,
            targets=[[snapshot._steps[i][0], snapshot._steps[i][1]] for i in epoch._order],
        )
        return result, self.publish_receipt()

    def publish_receipt(self):
        """Retry just the idempotent receipt write if acknowledgement failed, never the optimizer."""
        _chk(self._receipt is not None, "training has not completed")
        return self.client.create_run(
            self.prefix,
            self.model_id,
            self.tokenizer,
            run_id=self.round_id,
            tags=self._receipt,
            status="Succeeded",
            dataset="training-receipt",
        )
