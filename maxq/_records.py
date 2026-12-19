"""Conditional agent-run writes and exact record reads over /v1/s3."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, NamedTuple

from . import _blake3
from .errors import IntegrityError, InvalidInputError, _chk
from .mqtr import TrainingBatch, decode_mqtr
from .query import Expression, Selection
from .types import (
    _CANON_UUID_RE,
    LogprobEncoding,
    LossMask,
    StepInput,
    StepRole,
    TokenizerSpec,
    ToolCallSpan,
    format_run_id,
)

if TYPE_CHECKING:
    from .training import HistoryTrainingCollection, HistoryTrainingPlan

_PATH = "/v1/s3/record"


class RunStatus(str, Enum):
    RUNNING = "Running"
    SUCCEEDED = "Succeeded"
    FAILED = "Failed"
    CANCELLED = "Cancelled"


class FilterOp(str, Enum):
    EQ = "Eq"
    NE = "Ne"
    GT = "Gt"
    GTE = "Gte"
    LT = "Lt"
    LTE = "Lte"
    CONTAINS = "Contains"


class AttrFilter(NamedTuple):
    key: str
    op: FilterOp
    value: Any


@dataclass
class RunMeta:
    run_id: str
    revision: int
    dataset: str
    model_id: str
    tokenizer: TokenizerSpec
    created_at_ns: int
    updated_at_ns: int
    tags: dict[str, Any]
    legal_hold: bool
    parent_run_id: str | None
    fork_step_idx: int | None
    fork_token_offset: int | None
    status: RunStatus
    total_reward: float | None
    step_count: int
    total_tokens: int
    score: float | None = None

    @property
    def id(self) -> str:
        """Run identifier for corpus.run() and corpus.export()."""
        return self.run_id

    @classmethod
    def from_wire(cls, data):
        return cls(
            **{
                **data,
                "tokenizer": TokenizerSpec.from_wire_dict(data["tokenizer"]),
                "status": RunStatus(data["status"]),
            }
        )


@dataclass
class RunRecord(RunMeta):
    steps: list[StepInput] = field(default_factory=list)
    embedding: list[float] | None = None
    atif: str | None = None

    @property
    def tokens(self) -> list[int]:
        return [t for step in self.steps for t in step.tokens]


def _step(s: StepInput):
    role = StepRole.from_wire(s.role)
    mask, lp, kv = s.loss_mask, s.logprobs, s.kv_cache_hash
    encoding = {}
    if type(s.role) is str:
        encoding["role"] = s.role
    if isinstance(mask, LossMask):
        encoding["mask"] = True
        mask = mask.to_list(len(s.tokens))
    if isinstance(lp, LogprobEncoding):
        encoding["lp"] = lp._asdict()
        lp = lp.to_f32_list()
    if isinstance(kv, bytes):
        encoding["kv_bytes"] = True
        kv = kv.hex()
    return {
        **vars(s),
        "role": role if isinstance(role, StepRole) else {"Custom": role},
        "loss_mask": None if mask is None else [int(v) for v in mask],
        "logprobs": lp,
        "kv_cache_hash": kv,
        "encoding": encoding,
        "tool_calls": [t._asdict() for t in s.tool_calls],
    }


def _decode_step(data):
    enc = data.pop("encoding") or {}
    if "role" in enc:
        data["role"] = enc["role"]
    if enc.get("mask"):
        data["loss_mask"] = LossMask.from_bools(data["loss_mask"])
    if "lp" in enc:
        lp = enc["lp"]
        data["logprobs"] = LogprobEncoding(**{**lp, "values": tuple(lp["values"])})
    if enc.get("kv_bytes"):
        data["kv_cache_hash"] = bytes.fromhex(data["kv_cache_hash"])
    data["tool_calls"] = [ToolCallSpan(**t) for t in data["tool_calls"]]
    return StepInput(**data)


def _head(steps, at_step, at_token):
    _chk(at_step is None or at_token is None, "specify one branch position")
    if at_token is None:
        n = len(steps) if at_step is None else at_step + 1
        _chk(0 < n <= len(steps), "invalid fork step")
        return steps[:n]
    _chk(type(at_token) is int and at_token > 0, "invalid fork length")
    for i, s in enumerate(steps):
        if at_token <= len(s.tokens):
            if at_token == len(s.tokens):
                return steps[: i + 1]
            data = _step(s)
            for k in ("tokens", "loss_mask", "logprobs"):
                if data[k] is not None:
                    data[k] = data[k][:at_token]
            if "lp" in data["encoding"]:
                lp = data["encoding"]["lp"]
                lp["values"] = lp["values"][:at_token]
            chat = "maxq.chat.message" in s.attributes or "maxq.chat.partial" in s.attributes
            data["attributes"] = {"maxq.chat.partial": True} if chat else {}
            data["tool_calls"] = []
            data["reward"] = None
            data["kv_cache_hash"] = None
            data["encoding"].pop("kv_bytes", None)
            return steps[:i] + [_decode_step(data)]
        at_token -= len(s.tokens)
    raise InvalidInputError("fork past end of run")


def _uses_clause(term, clause):
    if isinstance(term, dict):
        return clause in term or any(_uses_clause(child, clause) for child in term.values())
    return isinstance(term, (list, tuple)) and any(_uses_clause(child, clause) for child in term)


def _check_history_ids(ids: Sequence[str]) -> None:
    previous = ""
    for rid in ids:
        _chk(
            type(rid) is str and _CANON_UUID_RE(rid) is not None and rid > previous,
            "expected strictly increasing history run IDs",
            IntegrityError,
        )
        previous = rid


def _history_training_tokens(rows: Selection, max_runs: int) -> int:
    _chk(type(rows.total) is int and rows.total >= 0, "invalid history count", IntegrityError)
    if rows.total > max_runs:
        raise InvalidInputError(
            f"history query matched {rows.total} runs, exceeding max_runs={max_runs}", code="HISTORY_MAX_RUNS_EXCEEDED"
        )
    _chk(isinstance(rows.run_ids, list) and len(rows) == rows.total, "incomplete history selection", IntegrityError)
    _check_history_ids(rows.run_ids)
    if not rows:
        _chk(rows.groups == [], "unexpected groups for empty history selection", IntegrityError)
        return 0
    if len(rows.groups) != 1 or rows.groups[0]["key"] != "source-ids":
        raise InvalidInputError("history matches require source token IDs", code="HISTORY_SOURCE_IDS_REQUIRED")
    stats = rows.groups[0]["stats"]
    _chk(type(stats["runs"]) is int and stats["runs"] == rows.total, "incomplete source ID coverage", IntegrityError)
    tokens = stats["tokens"]
    _chk(type(tokens) is int and tokens >= 0, "invalid history token count", IntegrityError)
    return tokens


def _history_batch(
    client: RecordClient, prefix: str, ids: list[str], tokenizer: TokenizerSpec | None, **options
) -> TrainingBatch:
    batch = client.export_training_batch(
        prefix, ids, history=True, grpo_advantages=False, detect_shared_prefixes=False, **options
    )
    _chk(batch.run_ids == ids, "history export run IDs differ from selection", IntegrityError)
    _chk(tokenizer is None or batch.tokenizer == tokenizer, "history export tokenizer changed", IntegrityError)
    return batch


class RecordClient:
    def _change(self, prefix, run_id, tokenizer, revision, steps, **fields):
        _chk(isinstance(tokenizer, TokenizerSpec), "Pass tokenizer=TokenizerSpec for IDs or use chat.ingest for text")
        body = {
            "run_id": format_run_id(run_id),
            "tokenizer": tokenizer.to_wire_dict(),
            "revision": revision,
            "steps": [_step(s) for s in steps],
            **fields,
        }
        return RunMeta.from_wire(
            self._post(
                _PATH,
                body,
                query={"prefix": prefix},
                extra_headers={"X-MaxQ-Tokenizer-Hash": tokenizer.tokenizer_hash_hex},
            )
        )

    def create_run(
        self,
        prefix,
        model_id,
        tokenizer=None,
        tags=None,
        *,
        run_id=None,
        initial_steps=(),
        dataset="agent",
        legal_hold=False,
        parent_run_id=None,
        fork_step_idx=None,
        fork_token_offset=None,
        **fields,
    ) -> RunMeta:
        from .session import new_run_id

        identity = dict(
            model_id=model_id,
            dataset=dataset,
            tags=dict(tags or {}),
            legal_hold=legal_hold,
            parent_run_id=parent_run_id,
            fork_step_idx=fork_step_idx,
            fork_token_offset=fork_token_offset,
        )
        rid = new_run_id() if run_id is None else run_id
        return self._change(prefix, rid, tokenizer, 0, initial_steps or (), create=identity, **fields)

    def append_steps(
        self,
        prefix,
        run_id,
        steps: Sequence[StepInput],
        expected_tokenizer: TokenizerSpec,
        *,
        revision: int,
        status=None,
        total_reward=None,
        **fields,
    ) -> RunMeta:
        """Retry with the same revision and identical payload, never a new revision."""
        return self._change(
            prefix, run_id, expected_tokenizer, revision, steps, status=status, total_reward=total_reward, **fields
        )

    def get_run(self, prefix, run_id, *, history=False) -> RunRecord:
        query = {"prefix": prefix, "run_id": format_run_id(run_id)}
        if history:
            query["history"] = "true"
        res = self._get(_PATH, query)
        return RunRecord(
            **vars(RunMeta.from_wire(res["run"])),
            steps=[_decode_step(d) for d in res["steps"]],
            embedding=res["embedding"],
            atif=res["atif"],
        )

    def replay(self, prefix, run_id, start_token=None, end_token=None) -> list[int]:
        q = {"prefix": prefix, "run_id": format_run_id(run_id), "start": start_token or 0}
        if end_token is not None:
            q["end"] = end_token
        return self._get(_PATH, q)["tokens"]

    def delete_run(self, prefix, run_id):
        return self._call("DELETE", _PATH, query={"prefix": prefix, "run_id": format_run_id(run_id)})

    def fork_run(
        self,
        prefix,
        parent_run_id,
        at_step=None,
        at_token=None,
        tags=None,
        *,
        new_run_id=None,
        model_id=None,
        append_steps=(),
        **fields,
    ):
        """Create an editable prefix reference. Only new steps are uploaded."""
        from .session import new_run_id as new_id

        _chk(at_step is None or at_token is None, "specify one branch position")
        _chk(at_token is None or at_token > 0, "invalid fork length")
        body = dict(
            parent_run_id=format_run_id(parent_run_id),
            run_id=format_run_id(new_run_id) if new_run_id is not None else new_id(),
            at_step=at_step,
            at_token=at_token,
            tags=tags,
            model_id=model_id,
            steps=[_step(s) for s in append_steps],
            **fields,
        )
        return RunMeta.from_wire(self._post(_PATH + "/fork", body, query={"prefix": prefix}))

    def upsert_embedding(self, prefix, run_id, embedding, *, expected: RunMeta | None = None) -> RunMeta:
        """Pass the previous write receipt to avoid loading the whole trajectory before editing.

        Retry an uncertain result with that same receipt and identical embedding.
        Without a receipt, read the current run first as in earlier SDK versions.
        """
        r = self.get_run(prefix, run_id) if expected is None else expected
        _chk(isinstance(r, RunMeta) and r.run_id == format_run_id(run_id), "expected a receipt for this run")
        return self._change(prefix, run_id, r.tokenizer, r.revision, [], embedding=list(embedding))

    def search(self, prefix, query_tokens=None, query_vector=None, filters=None, top_k=10, *, offset=0, **criteria):
        """Exact contiguous token and cosine search. Apply metadata predicates before ranking."""
        if filters is not None:
            criteria["filters"] = [f._asdict() if isinstance(f, AttrFilter) else f for f in filters]
        if isinstance(criteria.get("tokenizer_hash"), bytes):
            criteria["tokenizer_hash"] = criteria["tokenizer_hash"].hex()
        if "role" in criteria:
            criteria["role"] = StepRole.from_wire(criteria["role"])
        req = dict(
            prefix=prefix, query_tokens=query_tokens, query_vector=query_vector, limit=top_k, offset=offset, **criteria
        )
        return [RunMeta.from_wire(hit) for hit in self._post(_PATH + "/search", req)["hits"]]

    def list_runs(self, prefix, *, limit=None, offset=0, **criteria):
        if limit is not None:
            return self.search(prefix, top_k=limit, offset=offset, **criteria)
        out = []
        while True:
            page = self.search(prefix, top_k=1000, offset=offset + len(out), **criteria)
            out.extend(page)
            if len(page) < 1000:
                return out

    def lineage(self, prefix, run_id):
        runs = {r.run_id: r for r in self.list_runs(prefix)}
        chain = []
        rid = format_run_id(run_id)
        while rid in runs:
            item = runs.pop(rid)
            chain.append(item)
            rid = item.parent_run_id
        return chain

    def export_training_batch(
        self,
        prefix,
        run_ids=None,
        grpo_advantages=True,
        *,
        tokenizer=None,
        max_tokens_per_batch=None,
        grpo_eps=1e-8,
        detect_shared_prefixes=True,
        raw=False,
        history_seals=None,
        **criteria,
    ):
        """MQTR v1, in supplied ID order or ascending ID order, without splitting runs."""
        req = self._training_request(
            prefix,
            run_ids,
            tokenizer,
            grpo_advantages,
            grpo_eps,
            detect_shared_prefixes,
            max_tokens_per_batch,
            criteria,
        )
        if history_seals is not None:
            req["history_seals"] = history_seals
        want_digest = not raw and _blake3._pip_blake3 is None
        _, headers, body = self._request_raw(
            "POST",
            _PATH + "/training",
            json_body=req,
            accept="application/octet-stream",
            extra_headers={"x-maxq-want-digest": "sha-256"} if want_digest else None,
        )
        if raw:
            return bytes(body)
        if want_digest and headers and "x-maxq-sha256" in headers:
            # The requested digest replaces the embedded BLAKE3 check, even if that trailer is already wrong.
            if hashlib.sha256(body).hexdigest() != headers["x-maxq-sha256"]:
                raise IntegrityError("training batch SHA-256 mismatch")
            return decode_mqtr(body, verify_checksum=False)
        return decode_mqtr(body)

    def _history_selection(self, prefix, where, runs_per_batch, max_runs, **options) -> tuple[Selection, int]:
        _chk(isinstance(where, Expression), "expected a query predicate")
        _chk(type(runs_per_batch) is int and runs_per_batch > 0, "runs_per_batch must be a positive integer")
        _chk(type(max_runs) is int and max_runs > 0, "max_runs must be a positive integer")
        rows = self.query(
            prefix, where, history=True, cold=True, order="id", limit=max_runs, group="tag.token_projection", **options
        )
        if _uses_clause(where.wire, "text"):
            missing = rows.report.get("missing_text_steps")
            _chk(type(missing) is int and missing >= 0, "invalid missing_text_steps count", IntegrityError)
            if missing != 0:
                raise InvalidInputError("history has steps without searchable text", code="HISTORY_MISSING_TEXT")
        return rows, _history_training_tokens(rows, max_runs)

    def history_training_plan(
        self,
        prefix: str,
        where: Expression,
        *,
        runs_per_batch: int = 32,
        max_runs: int = 100_000,
        max_tokens_per_batch: int = 0xFFFFFFFF,
        tokenizer: TokenizerSpec | None = None,
        reuse_history_index: bool = False,
    ) -> HistoryTrainingPlan:
        """Pin one complete source-ID selection and its whole-run batches for later replay.

        Keep history fixed while planning. A run exceeding the token bound fails the plan.
        Pass tokenizer to require the same expected tokenizer on every worker and restart.
        Set reuse_history_index to reuse a decoded index after fresh checkpoint and source checks.
        """
        from .training import HistoryTrainingPlan

        HistoryTrainingPlan._check_options(prefix, max_tokens_per_batch, tokenizer)
        _chk(type(reuse_history_index) is bool, "reuse_history_index must be a boolean")
        options = {"history_plan": True}
        if reuse_history_index:
            options["reuse_history_index"] = True
        rows, total = self._history_selection(prefix, where, runs_per_batch, max_runs, **options)
        lengths = rows.report.get("history_tokens")
        _chk(isinstance(lengths, list), "missing history token counts", IntegrityError)
        plan = HistoryTrainingPlan(
            prefix=prefix,
            run_ids=tuple(rows),
            history_tokens=tuple(lengths),
            history_seals=rows.report.get("history_seals"),
            runs_per_batch=runs_per_batch,
            max_tokens_per_batch=max_tokens_per_batch,
            tokenizer=tokenizer,
        )
        _chk(sum(lengths) == total, "history token counts differ from selection", IntegrityError)
        return plan

    def history_training_collection(
        self,
        prefixes: list[str] | tuple[str, ...],
        where: Expression,
        *,
        runs_per_batch: int = 32,
        max_runs: int = 100_000,
        max_tokens_per_batch: int = 0xFFFFFFFF,
        tokenizer: TokenizerSpec | None = None,
    ) -> HistoryTrainingCollection:
        """Pin independent history plans in explicit namespace order, with one total run budget.

        Keep all histories fixed during planning. There is no joint snapshot or cohort vote.
        """
        from .training import HistoryTrainingCollection

        _chk(type(prefixes) in (list, tuple), "expected an ordered list or tuple of history prefixes")
        ordered = tuple(prefixes)
        HistoryTrainingCollection._check_prefixes(ordered)
        _chk(isinstance(where, Expression), "expected a query predicate")
        _chk(not _uses_clause(where.wire, "cohort"), "cohort predicates are ambiguous across history namespaces")
        _chk(type(max_runs) is int and max_runs > 0, "max_runs must be a positive integer")
        remaining = max_runs
        plans = []
        for prefix in ordered:
            # A full budget still requires proving that every remaining selection is empty.
            plan = self.history_training_plan(
                prefix,
                where,
                runs_per_batch=runs_per_batch,
                max_runs=max(1, remaining),
                max_tokens_per_batch=max_tokens_per_batch,
                tokenizer=tokenizer,
            )
            remaining -= len(plan.run_ids)
            _chk(remaining >= 0, f"history collection exceeds max_runs={max_runs}")
            plans.append(plan)
        return HistoryTrainingCollection(tuple(plans))

    def history_training_batches(
        self, prefix: str, where: Expression, *, runs_per_batch: int = 32, max_runs: int = 100_000
    ) -> Iterator[TrainingBatch]:
        """Export all matching source-ID runs from a fixed history in ascending ID order.

        One query holds up to max_runs IDs; larger selections fail before export.
        Batches bound runs, not bytes. No cross-request snapshot: keep the history
        unchanged and exhaust the iterator successfully before publishing results.
        """
        rows, remaining = self._history_selection(prefix, where, runs_per_batch, max_runs)
        tokenizer = None
        for start in range(0, len(rows), runs_per_batch):
            ids = rows[start : start + runs_per_batch]
            batch = _history_batch(self, prefix, ids, tokenizer)
            tokenizer = batch.tokenizer
            remaining -= batch.total_tokens
            if remaining < 0 or (start + len(ids) == len(rows) and remaining != 0):
                raise IntegrityError("history export token count differs from selection")
            yield batch

    def export_dataset(self, prefix, path, *, layout="aligned", decode=None, columnar=None, **selection):
        """Freeze one selection and verify the trainer files before publishing the directory."""
        snapshot = self.training_snapshot(prefix, **selection)
        return snapshot.write(path, layout=layout, decode=decode, columnar=columnar)

    def training_snapshot(self, prefix, *, tokenizer, run_ids=None, grpo_advantages=True, grpo_eps=1e-8, **criteria):
        """Freeze selected records, step boundaries and training columns in a single export."""
        from .training import Snapshot

        req = self._training_request(prefix, run_ids, tokenizer, grpo_advantages, grpo_eps, False, None, criteria)
        ids = req["run_ids"]
        _chk(ids is None or len(set(ids)) == len(ids), "duplicate snapshot run id")
        req["step_snapshot"] = True
        _, _, body = self._request_raw("POST", _PATH + "/training", json_body=req, accept="application/octet-stream")
        result = Snapshot(body, req)
        _chk(result.batch.tokenizer == tokenizer, "snapshot tokenizer mismatch")
        return result

    @staticmethod
    def _training_request(
        prefix, run_ids, tokenizer, grpo_advantages, grpo_eps, detect_shared_prefixes, max_tokens_per_batch, criteria
    ):
        if isinstance(criteria.get("tokenizer_hash"), bytes):
            criteria["tokenizer_hash"] = criteria["tokenizer_hash"].hex()
        if criteria.get("filters"):
            criteria["filters"] = [f._asdict() if isinstance(f, AttrFilter) else f for f in criteria["filters"]]
        return dict(
            query=dict(prefix=prefix, **criteria),
            run_ids=None if run_ids is None else [format_run_id(r) for r in run_ids],
            tokenizer=tokenizer.to_wire_dict() if tokenizer else None,
            grpo_advantages=grpo_advantages,
            max_tokens_per_batch=max_tokens_per_batch,
            grpo_eps=grpo_eps,
            detect_shared_prefixes=detect_shared_prefixes,
        )

    def diff(self, prefix, left_run_id, right_run_id, *, include_tokens=False):
        """All differing token windows. The fast s3_diff returns just the bounding window."""
        import difflib
        from .types import DiffResult, DiffSegment

        a = self.s3_rebuild(prefix, left_run_id)
        b = self.s3_rebuild(prefix, right_run_id)
        x, y = a.tokens_array, b.tokens_array
        blocks = difflib.SequenceMatcher(None, x, y, autojunk=False).get_opcodes()
        segments = [
            DiffSegment(
                (i, j),
                (k, right_end),
                list(x[i:j]) if include_tokens else [],
                list(y[k:right_end]) if include_tokens else [],
            )
            for kind, i, j, k, right_end in blocks
            if kind != "equal"
        ]
        first = segments[0].left_token_range[0] if segments else len(x)
        last = len(x) - segments[-1].left_token_range[1] if segments else 0
        return DiffResult(a.run_id, b.run_id, not segments, first, last, len(x), len(y), segments)

    def exact_lcp(self, prefix, tokens, *, top_k=10, min_prefix_tokens=1, **criteria):
        """Unbounded prefix match. With metadata filters, search the editable records only.

        Without filters use all run ids, including unindexed commits. Rechecking
        just the bounded index's top k can miss any of the ties at its cutoff.
        """
        from .types import LcpMatch

        _chk(top_k > 0 and min_prefix_tokens > 0, "invalid prefix bounds")
        if criteria:
            hits = self.search(prefix, prefix_tokens=tokens, top_k=top_k, **criteria)
            return [LcpMatch(h.run_id, int(h.score)) for h in hits if h.score >= min_prefix_tokens]
        ids = self.s3_run_ids(prefix)
        best = []
        for i in range(0, len(ids), 32):
            for r in self.s3_rebuild_many(prefix, ids[i : i + 32]):
                n = 0
                for x, y in zip(r.tokens_array, tokens):
                    if x != y:
                        break
                    n += 1
                if n >= min_prefix_tokens:
                    best.append(LcpMatch(r.run_id, n))
            best.sort(key=lambda m: -m.matched_prefix_tokens)
            del best[top_k:]
        return best
