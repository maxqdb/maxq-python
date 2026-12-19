"""`AgentSession` (client-side step buffer committed to an S3 namespace) and the OpenAI/vLLM/SGLang adapter."""

from __future__ import annotations
import hashlib
import os
import struct
import threading
import time
from typing import Any, Callable, Mapping, Sequence
from .client import MaxQClient
from ._records import RunStatus, RunMeta, _head
from .types import TokenizerSpec
from .dataset import encode_mqin_v2
from .errors import _chk
from .otel import _get
from .types import (
    AttrPrimitive,
    LogprobEncoding,
    RunIdLike,
    StepInput,
    StepRole,
    ToolCallSpan,
    format_run_id,
)

_OptI = int | None
_OptF = float | None
_OptS = str | None


def _parse_vllm_tid(tok: Any) -> _OptI:
    if isinstance(tok, int) and not isinstance(tok, bool):
        return tok
    return int(tok[9:]) if (isinstance(tok, str) and tok.startswith("token_id:") and tok[9:].isdigit()) else None


def _extract_choice_tokens(choice: Any) -> tuple[list[int], list[float], bool]:
    tokens = []
    lps = []
    has_lp = False
    dids = _get(choice, "token_ids")
    lp_obj = _get(choice, "logprobs")
    clps = _get(lp_obj, "content")
    if clps:
        elps = [float(_get(it, "logprob")) if _get(it, "logprob") is not None else 0.0 for it in clps]
        any_lp = any(_get(it, "logprob") is not None for it in clps)
        eids = [
            _get(it, "token_id") if _get(it, "token_id") is not None else _parse_vllm_tid(_get(it, "token"))
            for it in clps
        ]
        if dids is not None:
            tokens = [int(t) for t in dids]
            if any_lp and len(elps) == len(tokens):
                lps = elps
                has_lp = True
        elif eids and all(t is not None for t in eids):
            tokens = [int(t) for t in eids if t is not None]
            if any_lp:
                lps = elps
                has_lp = True
    if not tokens and dids is not None:
        tokens = [int(t) for t in dids]
    if not tokens and lp_obj is not None:
        lp_ids = _get(lp_obj, "token_ids")
        if lp_ids:
            tokens = [int(t) for t in lp_ids]
        elif _get(lp_obj, "tokens"):
            parsed = [_parse_vllm_tid(t) for t in _get(lp_obj, "tokens")]
            if all(t is not None for t in parsed):
                tokens = [int(t) for t in parsed if t is not None]
        lpv = _get(lp_obj, "token_logprobs") if tokens else None
        if lpv and len(lpv) == len(tokens):
            lps = [float(v) if v is not None else 0.0 for v in lpv]
            has_lp = any(v is not None for v in lpv)
    return tokens, lps, has_lp


def wrap_openai_response(
    response: Any,
    *,
    role: StepRole | str = StepRole.ASSISTANT,
    choice_index: int = 0,
    reward: _OptF = None,
    attributes: Mapping[str, AttrPrimitive] | None = None,
    loss_mask: Any = None,
    latency_us: int = 0,
    tokenizer_fn: Callable[[str], Sequence[int]] | None = None,
) -> StepInput:
    choices = _get(response, "choices")
    choice = choices[choice_index] if choices and len(choices) > choice_index else None
    tokens = []
    lps = []
    has_lp = False
    for e in _get(_get(response, "meta_info"), "output_token_logprobs") or ():
        if isinstance(e, (list, tuple)) and len(e) >= 2:
            tokens.append(int(e[1]))
            lps.append(float(e[0]) if e[0] is not None else 0.0)
            has_lp = has_lp or (e[0] is not None)
    if not tokens and choice is not None:
        tokens, lps, has_lp = _extract_choice_tokens(choice)
    if not tokens and choice is not None and tokenizer_fn is not None:
        msg = _get(choice, "message")
        text = _get(msg, "content") if msg is not None else _get(choice, "text")
        if isinstance(text, str):
            tokens = [int(t) for t in tokenizer_fn(text)]
    _chk(bool(tokens), "could not extract token_ids from response")
    tcs = []
    for tc in _get(_get(choice, "message"), "tool_calls") or ():
        fn = _get(_get(tc, "function"), "name") or _get(tc, "name")
        if isinstance(fn, str) and fn:
            cid = _get(tc, "id")
            tcs.append(ToolCallSpan(fn, 0, len(tokens), str(cid) if cid is not None else None))
    merged: dict[str, AttrPrimitive] = {
        k: v
        for k, v in (
            ("model", _get(response, "model")),
            ("response_id", _get(response, "id")),
            ("finish_reason", _get(choice, "finish_reason")),
        )
        if isinstance(v, str) and v
    }
    if attributes:
        merged.update(attributes)
    return StepInput(
        role=role,
        tokens=tokens,
        latency_us=int(latency_us),
        reward=reward,
        tool_calls=tcs,
        attributes=merged,
        loss_mask=loss_mask,
        logprobs=LogprobEncoding.exact_f32(lps) if has_lp else LogprobEncoding.none(),
    )


_RUN_ID_LOCK = threading.Lock()
_LAST_RUN_ID = [0]
_RAND_A_MASK = (1 << 12) - 1
_RAND_B_MASK = (1 << 62) - 1


def new_run_id() -> str:
    """Return a time-ordered UUIDv7 run id that is strictly increasing within this process.

    Ids sort by creation time, which keeps catalogs and listings in commit order. The S3 fork route takes the same
    single-PUT path for any child id, so forks do not depend on this ordering.
    """
    ms = time.time_ns() // 1_000_000
    rand = int.from_bytes(os.urandom(10), "big")
    rand_a = (rand >> 62) & _RAND_A_MASK
    rand_b = rand & _RAND_B_MASK
    candidate = (ms << 80) | (0x7 << 76) | (rand_a << 64) | (0b10 << 62) | rand_b
    with _RUN_ID_LOCK:
        value = max(candidate, _LAST_RUN_ID[0] + 1)
        _LAST_RUN_ID[0] = value
    return format_run_id(value)


def _commit_mask(step: StepInput) -> Any:
    if step.loss_mask is not None:
        return step.loss_mask
    role = StepRole.from_wire(step.role)
    if isinstance(role, StepRole) and role.default_trainable:
        return [1] * len(step.tokens)
    return None


def _prefix_hash(steps):
    h = hashlib.sha256()
    for step in steps:
        role = StepRole.from_wire(step.role)
        tag = role.to_u8() if isinstance(role, StepRole) else 128 + role
        h.update(struct.pack("<BQ", tag, len(step.tokens)))
        # Bound the temporary argument vector even on a multi-million-token step.
        for start in range(0, len(step.tokens), 16384):
            chunk = step.tokens[start : start + 16384]
            h.update(struct.pack(f"<{len(chunk)}I", *chunk))
    return h.hexdigest()


class AgentSession:
    """Record an editable run by passing a tokenizer. Each step is durable by default.

    ``batch_size`` amortizes publication; only ``flush()`` or a successful automatic
    flush acknowledges the pending batch. Resume by id and continue at ``step_count``.
    Without recording options the original close-only, immutable recipe is used.
    """

    def __init__(
        self,
        client: MaxQClient,
        prefix: str,
        model_id: str = "",
        tokenizer: TokenizerSpec | None = None,
        *,
        tags: Mapping[str, AttrPrimitive] | None = None,
        batch_size: int | None = None,
        auto_flush_interval_s: float | None = None,
        legal_hold: bool = False,
        segmented: bool = False,
        run_id: RunIdLike | None = None,
        dataset: str = "agent",
        writer_id: int = 1,
    ) -> None:
        self.client = client
        self.prefix = prefix
        self.model_id = model_id
        self.dataset = dataset
        self.run_id = new_run_id() if run_id is None else format_run_id(run_id)
        self.writer_id = int(writer_id)
        self.reward: _OptF = None
        self.parent_run_id: _OptS = None
        self.fork_step_idx: _OptI = None
        self._parent: AgentSession | None = None
        self._lock = threading.RLock()
        self._steps: list[StepInput] = []
        self._inherited = 0
        self._reference: tuple[str, str] | None = None
        self._committed = False
        self._closed = False
        self.tokenizer = tokenizer
        self.tags = dict(tags or {})
        self.legal_hold = legal_hold
        self.segmented = segmented
        self._editable = tokenizer is not None or batch_size is not None or tags is not None or legal_hold or segmented
        self.batch_size = 1 if batch_size is None else batch_size
        self.interval = auto_flush_interval_s
        self._timer: threading.Timer | None = None
        self._error: Exception | None = None
        self.run_meta: RunMeta | None = None
        self.fork_token_offset: int | None = None
        _chk(self.batch_size > 0 and (self.interval is None or self.interval > 0), "invalid flush policy")
        _chk(
            tokenizer is not None or not (self._editable or self.interval),
            "Pass tokenizer=TokenizerSpec for durable sessions or use chat.ingest for text",
        )

    @classmethod
    def resume(
        cls,
        client: MaxQClient,
        prefix: str,
        run_id: RunIdLike,
        *,
        batch_size: int = 1,
        auto_flush_interval_s: float | None = None,
        tokenizer: TokenizerSpec | None = None,
    ) -> AgentSession:
        from .errors import TokenizerMismatchError

        run = client.get_run(prefix, run_id)
        if tokenizer is not None and run.tokenizer != tokenizer:
            raise TokenizerMismatchError("resume tokenizer mismatch")
        obj = cls(
            client,
            prefix,
            run.model_id,
            run.tokenizer,
            run_id=run.run_id,
            tags=run.tags,
            dataset=run.dataset,
            batch_size=batch_size,
            auto_flush_interval_s=auto_flush_interval_s,
            legal_hold=run.legal_hold,
        )
        obj._steps = run.steps.copy()
        obj.run_meta = run
        obj.parent_run_id = run.parent_run_id
        obj.fork_step_idx = run.fork_step_idx
        obj.fork_token_offset = run.fork_token_offset
        if not any(s.reward is not None for s in run.steps):
            obj.reward = run.total_reward
        obj._closed = run.status != RunStatus.RUNNING
        obj._committed = True
        return obj

    @property
    def pending_count(self) -> int:
        return len(self._steps) - (self.run_meta.step_count if self.run_meta else 0)

    def _auto_flush(self):
        with self._lock:
            if not self._closed and threading.current_thread() is self._timer:
                try:
                    self.flush()
                except Exception as exc:
                    self._error = exc

    def _cancel_timer(self):
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def flush(self, *, status=RunStatus.RUNNING) -> RunMeta:
        with self._lock:
            _chk(self._editable and not self._closed, "flush requires an open durable session")
            self._cancel_timer()
            fields = dict(status=status, total_reward=self._run_reward())
            if self.run_meta is None:
                if self.segmented:
                    fields["segmented"] = True
                self.run_meta = self.client.create_run(
                    self.prefix,
                    self.model_id,
                    self.tokenizer,
                    self.tags,
                    run_id=self.run_id,
                    dataset=self.dataset,
                    initial_steps=self._steps,
                    legal_hold=self.legal_hold,
                    parent_run_id=self.parent_run_id,
                    fork_step_idx=self.fork_step_idx,
                    fork_token_offset=self.fork_token_offset,
                    **fields,
                )
            elif (
                self.pending_count
                or status != RunStatus.RUNNING
                or fields["total_reward"] != self.run_meta.total_reward
            ):
                self.run_meta = self.client.append_steps(
                    self.prefix,
                    self.run_id,
                    self._steps[self.run_meta.step_count :],
                    self.tokenizer,
                    revision=self.run_meta.revision,
                    expected_created_at_ns=self.run_meta.created_at_ns,
                    **fields,
                )
            self._committed = True
            self._error = None
            return self.run_meta

    @property
    def step_count(self) -> int:
        return len(self._steps)

    @property
    def total_tokens(self) -> int:
        return sum(len(s.tokens) for s in self._steps)

    @property
    def committed(self) -> bool:
        """True once the run is durable on the server."""
        return self._committed

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def steps(self) -> list[StepInput]:
        with self._lock:
            return list(self._steps)

    def __enter__(self) -> AgentSession:
        return self

    def __exit__(self, exc_type: Any, *_: Any) -> None:
        if exc_type is None:
            self.close()
            return
        with self._lock:
            self._cancel_timer()
            if self._editable and not self._closed:
                self.flush(status=RunStatus.FAILED)
            self._closed = True

    def record_step_input(self, step: StepInput) -> AgentSession:
        with self._lock:
            _chk(not self._closed, "session closed")
            if self._error is not None:
                raise self._error
            self._steps.append(step)
            if self._editable:
                if self.pending_count >= self.batch_size:
                    self.flush()
                elif self.interval and self._timer is None:
                    self._timer = threading.Timer(self.interval, self._auto_flush)
                    self._timer.daemon = True
                    self._timer.start()
        return self

    def record_step(self, role: StepRole | str, tokens: Sequence[int], **fields: Any) -> AgentSession:
        return self.record_step_input(StepInput(role=role, tokens=[int(t) for t in tokens], **fields))

    def record_tool_call(
        self,
        name: str,
        tokens: Sequence[int],
        *,
        call_id: _OptS = None,
        exit_code: _OptI = None,
        token_start: int = 0,
        token_len: int | None = None,
        role: StepRole | str = StepRole.TOOL_CALL,
        **fields: Any,
    ) -> AgentSession:
        span = ToolCallSpan(
            name, token_start, len(tokens) - token_start if token_len is None else token_len, call_id, exit_code
        )
        return self.record_step(role, tokens, tool_calls=[span], **fields)

    def record_openai_response(self, response: Any, **kw: Any) -> AgentSession:
        return self.record_step_input(wrap_openai_response(response, **kw))

    def _run_reward(self) -> _OptF:
        if self.reward is not None:
            return self.reward
        rewards = [s.reward for s in self._steps if s.reward is not None]
        return rewards[-1] if rewards else None

    def _encode_run(self, reference: tuple[str, str] | None) -> bytearray:
        steps = [
            {"role": s.role, "tokens": s.tokens, "loss_mask": _commit_mask(s), "logprobs": s.logprobs}
            for s in self._steps[self._inherited if reference else 0 :]
        ]
        run: dict[str, Any] = {
            "run_id": self.run_id,
            "dataset": self.dataset,
            "model": self.model_id,
            "steps": steps,
            "reward": self._run_reward(),
        }
        if self.parent_run_id is not None:
            run["parent_run_id"] = reference[0] if reference else self.parent_run_id
            run["fork_step_idx"] = self.fork_step_idx
        buf, _ = encode_mqin_v2([run])
        if reference:
            # A reward-only fork has no final suffix step on which MQIN could carry its reward.
            link = struct.pack("<16sf", bytes.fromhex(reference[1])[::-1], self.reward or 0.0)
            # A pure catalog edge may point through to a longer ancestor recipe.
            if self.fork_token_offset is not None or reference[0] != self.parent_run_id:
                keep = len(self._steps[self._inherited - 1].tokens)
                return bytearray(b"MQST\x01\0" + link + struct.pack("<Q", keep)) + buf
            return bytearray(b"MQSX" + link) + buf
        return buf

    def _commit(self) -> dict[str, Any]:
        parent = self._parent
        pure = parent is not None and len(self._steps) == self._inherited and self.reward is None
        if pure and parent is not None and parent.committed:
            result = self.client.s3_fork_run(
                self.prefix,
                parent.run_id,
                fork_step_idx=self.fork_step_idx or 0,
                fork_token_len=self.total_tokens,
                child_run_id=self.run_id,
            )
            self._reference = parent._reference
            return result
        reference = parent._reference if parent is not None and parent.committed else None
        result = self.client.s3_commit_v4(
            self.prefix, self._encode_run(reference), writer_id=self.writer_id, _session=True
        )
        if "session_ref" in result:
            self._reference = (self.run_id, result["session_ref"])
        return result

    def close(self, *, status=RunStatus.SUCCEEDED) -> dict[str, Any] | RunMeta | None:
        """Commit the run (once) and stop accepting steps; returns the commit report, or None if nothing was sent.

        If the commit request fails the session stays open, so `close()` can be retried.
        """
        with self._lock:
            if self._closed:
                return None
            if self._editable:
                meta = self.flush(status=status)
                self._closed = True
                return meta
            res = self._commit() if self._steps else None
            self._committed = res is not None
            self._closed = True
            return res

    def finish(self, reward: _OptF = None, status=RunStatus.SUCCEEDED) -> dict[str, Any] | RunMeta | None:
        """Set the run reward (if given) and `close()`; a reward on an already closed session is rejected."""
        with self._lock:
            if reward is not None:
                _chk(not self._closed, "session closed: the reward can no longer be committed")
                self.reward = float(reward)
            return self.close(status=status)

    def fork(
        self,
        at_step: _OptI = None,
        *,
        at_token=None,
        tags=None,
        model_id=None,
        batch_size=None,
        append_steps=(),
        run_id=None,
    ) -> AgentSession:
        """Branch after a step or a token prefix. Flush pending editable parent steps before branching."""
        with self._lock:
            if self._editable:
                if self.pending_count:
                    self.flush()
                child = AgentSession(
                    self.client,
                    self.prefix,
                    model_id if model_id is not None else self.model_id,
                    self.tokenizer,
                    tags=self.tags if tags is None else tags,
                    dataset=self.dataset,
                    batch_size=self.batch_size if batch_size is None else batch_size,
                    auto_flush_interval_s=self.interval,
                    run_id=run_id,
                )
                child._steps = _head(self._steps, at_step, at_token)
                child.parent_run_id = self.run_id
                child.fork_step_idx = child.step_count - 1
                child.fork_token_offset = at_token
                expected = dict(
                    created_at_ns=self.run_meta.created_at_ns,
                    dataset=self.run_meta.dataset,
                    tokenizer=self.run_meta.tokenizer.to_wire_dict(),
                    prefix_sha256=_prefix_hash(child._steps),
                )
                child._steps.extend(append_steps)
                child.run_meta = self.client.fork_run(
                    self.prefix,
                    self.run_id,
                    at_step=child.fork_step_idx if at_token is None else None,
                    at_token=at_token,
                    model_id=child.model_id,
                    tags=child.tags,
                    new_run_id=child.run_id,
                    expected_parent=expected,
                    append_steps=child._steps[child.fork_step_idx + 1 :],
                    status=RunStatus.RUNNING,
                    total_reward=child._run_reward(),
                )
                child._committed = True
                return child
            child = AgentSession(
                self.client, self.prefix, self.model_id, dataset=self.dataset, writer_id=self.writer_id, run_id=run_id
            )
            child._steps = _head(self._steps, at_step, at_token)
            child._inherited = child.step_count
            child._parent = self
            child.parent_run_id = self.run_id
            child.fork_step_idx = child.step_count - 1
            child.fork_token_offset = at_token
            child._steps.extend(append_steps)
            return child

    def replay(self, start_token: _OptI = None, end_token: _OptI = None) -> list[int]:
        """Tokens `[start_token, end_token)` of the run: read back from S3 once committed, else from the buffer."""
        with self._lock:
            if self._committed and not (self._editable and self.pending_count):
                tokens = list(self.client.s3_rebuild(self.prefix, self.run_id).tokens_array)
            else:
                tokens = [t for s in self._steps for t in s.tokens]
        return tokens[start_token:end_token]
