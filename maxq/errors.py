"""Typed exception hierarchy for the MaxQ Python SDK."""

from __future__ import annotations
import builtins
from typing import Any


class MaxQError(Exception):
    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details or {}
        self._read_only = False

    @property
    def retryable(self) -> bool:
        """Whether the failed request can be retried without repeating a write."""
        if self.details.get("batches_committed"):
            return False
        if isinstance(self, RateLimitedError) and self.status_code == 429:
            return True
        return self._read_only and (isinstance(self, TransportError) or self.status_code in (408, 500, 502, 503, 504))

    @property
    def hint(self) -> str:
        """An actionable recovery step independent of the server's error message."""
        if self.details.get("batches_committed"):
            return "Check batches_committed and resume from the first uncommitted batch."
        if isinstance(self, AuthError):
            return "Check MAXQ_API_KEY and the API URL."
        if isinstance(self, MaxQPermissionError):
            return "Check the key's corpus and permissions."
        if isinstance(self, NotFoundError):
            return "Check the API URL, corpus and run ID."
        if isinstance(self, RateLimitedError) and self.retryable:
            return "Wait for retry_after_ms when provided, then retry the request."
        if self.retryable:
            return "Retry the read with backoff."
        if isinstance(self, TransportError) or (self.status_code or 0) >= 500:
            return "Check the connection and confirm whether the write succeeded before resubmitting."
        if isinstance(self, AlreadyExistsError):
            return "Read the existing run and check its revision."
        if isinstance(self, TokenizerMismatchError):
            return "Use the same tokenizer specification as the recorded run."
        if isinstance(self, (IntegrityError, CorruptionError)):
            return "Discard the incomplete result and verify the source."
        if isinstance(self, InvalidInputError):
            return self.message
        return "Check the error code and request parameters."


class MaxQPermissionError(MaxQError, builtins.PermissionError):
    def __init__(
        self,
        message: str,
        *,
        code: str | None = "FORBIDDEN",
        status_code: int | None = 403,
        details: dict[str, Any] | None = None,
    ) -> None:
        MaxQError.__init__(self, message, code=code, status_code=status_code, details=details)


PermissionError = MaxQPermissionError  # noqa: A001


class TokenizerMismatchError(MaxQError):
    def __init__(
        self,
        message: str,
        *,
        expected_tokenizer: Any = None,
        actual_tokenizer: Any = None,
        code: str | None = "TOKENIZER_MISMATCH",
        status_code: int | None = 409,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, code=code, status_code=status_code, details=details)
        self.expected_tokenizer = expected_tokenizer
        self.actual_tokenizer = actual_tokenizer


class RateLimitedError(MaxQError):
    """A pacing delay, not an account limit: send the same request again after `retry_after_ms`.

    `retry_at` is that moment as seconds since the epoch, when the client knew it.
    """

    def __init__(
        self,
        message: str,
        *,
        retry_after_ms: int | None = None,
        code: str | None = "RATE_LIMITED",
        status_code: int | None = 429,
        details: dict[str, Any] | None = None,
        retry_at: float | None = None,
    ) -> None:
        super().__init__(message, code=code, status_code=status_code, details=details)
        self.retry_after_ms = retry_after_ms
        self.retry_at = retry_at

    @property
    def retry_after_seconds(self) -> float | None:
        return None if self.retry_after_ms is None else self.retry_after_ms / 1000.0


class IndexBackpressureError(RateLimitedError):
    """A namespace needs indexer progress before accepting more writes."""


class BucketError(MaxQError):
    """A customer bucket or role failed. The stable S3_* reason is in code."""


class AuthError(MaxQError):
    pass


class NotFoundError(MaxQError):
    pass


class InvalidInputError(MaxQError):
    pass


class QuotaExceededError(MaxQError):
    pass


class AlreadyExistsError(MaxQError):
    """A creation, revision or session generation conflicts with the current recording."""


class BranchPinnedError(MaxQError):
    """A shared generation prevents physical erasure of a run."""


class LegalHoldError(MaxQError):
    pass


class IntegrityError(MaxQError):
    pass


class CorruptionError(MaxQError):
    pass


class TransportError(MaxQError):
    pass


def _chk(cond: bool, msg: str, exc: type[Exception] = InvalidInputError) -> None:
    if not cond:
        raise exc(msg)
