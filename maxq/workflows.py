"""Corpus and run handles backed by a shared HTTP connection pool."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ._records import AttrFilter, RunMeta, RunRecord, RunStatus
from .client import MaxQClient
from .errors import InvalidInputError, _chk
from .mqtr import TrainingBatch
from .types import RunIdLike, TokenizerSpec, format_run_id


class MaxQ(MaxQClient):
    """Connect using explicit settings or MAXQ_URL and MAXQ_API_KEY."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        *,
        timeout: float = 30.0,
        max_retries: int | None = None,
        rate_limit_wait: float | None = 120.0,
        pool_size: int = 16,
    ) -> None:
        if base_url is None:
            base_url = os.getenv("MAXQ_URL", "https://api.maxquery.dev")
        if api_key is None:
            api_key = os.getenv("MAXQ_API_KEY")
        if not api_key or not api_key.strip():
            raise InvalidInputError("Set MAXQ_API_KEY or pass api_key to MaxQ().")
        super().__init__(
            base_url,
            api_key,
            timeout=timeout,
            max_retries=max_retries,
            rate_limit_wait=rate_limit_wait,
            pool_size=pool_size,
        )

    def __enter__(self) -> MaxQ:
        return self

    def corpus(self, name: str) -> Corpus:
        """Select a corpus without making a request."""
        _chk(isinstance(name, str) and bool(name.strip()), "Provide a corpus name.")
        return Corpus(self, name)


@dataclass(frozen=True)
class Corpus:
    """A collection of trajectories on one MaxQ client."""

    _client: MaxQClient
    name: str

    def run(self, run_id: RunIdLike) -> Run:
        """Select a run without fetching its contents."""
        rid = format_run_id(run_id)
        _chk(bool(rid), "Provide a run ID.")
        return Run(self, rid)

    def search(
        self,
        *,
        status: RunStatus | str | None = None,
        limit: int = 10,
        offset: int = 0,
        query_tokens: Sequence[int] | None = None,
        query_vector: Sequence[float] | None = None,
        filters: Sequence[AttrFilter] | None = None,
    ) -> list[RunMeta]:
        """Find matching runs. Status accepts running, succeeded, failed or cancelled."""
        _chk(type(limit) is int and limit > 0, "limit must be a positive integer")
        _chk(type(offset) is int and offset >= 0, "offset must be a nonnegative integer")
        criteria = {}
        if status is not None:
            try:
                criteria["status"] = RunStatus(status.capitalize())
            except (ValueError, AttributeError):
                raise InvalidInputError("Choose running, succeeded, failed or cancelled.") from None
        return self._client.search(
            self.name,
            query_tokens=query_tokens,
            query_vector=query_vector,
            filters=filters,
            top_k=limit,
            offset=offset,
            **criteria,
        )

    def ingest(
        self,
        messages: list[dict[str, Any]] | str | bytes,
        *,
        model_id: str | None = None,
        tokenizer: TokenizerSpec | None = None,
        tags: dict[str, Any] | None = None,
        reward: float | None = None,
    ) -> RunMeta:
        """Save a conversation. Include token_ids on each message when providing a tokenizer."""
        from .chat import ingest

        return ingest(
            self._client, self.name, messages, model_id=model_id, tokenizer=tokenizer, tags=tags, reward=reward
        )

    def export(self, run_ids: Sequence[RunIdLike]) -> TrainingBatch:
        """Export selected runs in order as one verified training batch."""
        _chk(not isinstance(run_ids, (str, bytes)) and len(run_ids) > 0, "Pass a nonempty list of run IDs.")
        return self._client.export_training_batch(self.name, run_ids)


@dataclass(frozen=True)
class Run:
    """A reference to one saved trajectory."""

    corpus: Corpus
    id: str

    def get(self) -> RunRecord:
        """Load metadata and all recorded steps."""
        return self.corpus._client.get_run(self.corpus.name, self.id)

    def replay(self, *, start_token: int = 0, end_token: int | None = None) -> list[int]:
        """Read token IDs in the half-open interval [start_token, end_token)."""
        return self.corpus._client.replay(self.corpus.name, self.id, start_token, end_token)

    def fork(self, *, step: int, new_run_id: RunIdLike | None = None) -> RunMeta:
        """Create a branch including the specified zero-based step."""
        _chk(type(step) is int and step >= 0, "step must be a nonnegative integer")
        return self.corpus._client.fork_run(self.corpus.name, self.id, at_step=step, new_run_id=new_run_id)

    def export(self) -> TrainingBatch:
        """Export this run as a verified training batch."""
        return self.corpus.export([self.id])
