"""Python SDK for MaxQ."""

from __future__ import annotations
from ._records import AttrFilter, FilterOp, RunStatus, RunRecord, RunMeta
from ._atif_records import RebuiltModelInput, TokenProvenance
from .atif import (
    ATIF_SCHEMA_PREFIX,
    DEFAULT_ATIF_SCHEMA_VERSION,
    AtifAgent,
    AtifObservationResult,
    AtifSource,
    AtifStep,
    AtifToolCall,
    AtifTrajectory,
    atif_message_to_plain_text,
    atif_to_tcg_sessions,
)
from .client import S3_PREFIX_SEARCH_MAX_TOKENS, MaxQClient, diff_rebuilt_runs
from .dataset import (
    MaxQTrainingDataset,
    ReplayBuffer,
    encode_mqcg_bin,
    encode_mqin_v1,
    encode_mqin_v2,
    open_buffer as open,  # noqa
)
from .errors import (
    AuthError,
    BucketError,
    CorruptionError,
    IntegrityError,
    InvalidInputError,
    AlreadyExistsError,
    BranchPinnedError,
    LegalHoldError,
    MaxQError,
    MaxQPermissionError,
    NotFoundError,
    PermissionError,
    QuotaExceededError,
    IndexBackpressureError,
    RateLimitedError,
    TokenizerMismatchError,  # noqa: A004
    TransportError,
)
from .mqtr import (
    DEFAULT_GRPO_EPS,
    MQTR_CHECKSUM_LEN,
    MQTR_FLAG_BF16_LOGPROBS,
    MQTR_FLAG_HAS_R3_ROUTING,
    MQTR_FLAG_TREE_PACKED,
    MQTR_HEADER_LEN,
    MQTR_MAGIC,
    MQTR_SECTION_ALIGN,
    MQTR_V3_FLAG_HAS_BLOCK_SPARSE,
    MQTR_V3_FLAG_HAS_GSPO_RATIOS,
    MQTR_V3_FLAG_HAS_ISOEXEC,
    MQTR_V3_FLAG_HAS_KV_HINTS,
    MQTR_V3_FLAG_HAS_NODE_ADV_SUM,
    MQTR_V3_FLAG_HAS_R3_ROUTING,
    MQTR_V3_FLAG_HAS_REF_LOGPROBS,
    MQTR_V3_FLAG_HAS_ROLLOUT_LP64,
    MQTR_V3_FLAG_HAS_TOPK_DISTILL,
    MQTR_V3_FLAG_TREE_PACKED,
    MQTR_V3_HEADER_LEN,
    MQTR_V3_SECTION_ALIGN,
    MQTR_VERSION,
    MQTR_VERSION_V2,
    MQTR_VERSION_V3,
    BlockSparseTreeMask,
    KvPrefixHints,
    MqtrHeader,
    MqtrV3Batch,
    MqtrV3Header,
    PrefixGroup,
    RolloutCorrConfigV4,
    RolloutCorrOutputV4,
    TopKDistillLogprobs,
    TrainingBatch,
    TreePackedBatch,
    ZeroCopyBuffer,
    build_block_sparse_mask,
    compute_group_advantages,
    compute_group_advantages_f64,
    compute_grpo_advantages,
    compute_model_kv_sig,
    compute_rollout_correction,
    compute_rollout_correction_v4,
    decode_mqtr,
    encode_mqtr,
    encode_mqtr_v2,
    decode_mqtr_v2,
    decode_mqtr_v3,
    kv_prefix_hashes,
    parse_mqtr_header,
    parse_mqtr_v3_header,
)
from .otel import OtelSpanExporter, otel_to_tcg_sessions
from .primitives import (
    AdvantageRecomputeGroupStat,
    AdvantageRecomputeReport,
    AdvantageRecomputeRun,
    EntropyForkCandidate,
    EntropyForkMineReport,
    PackBudgetStats,
    PrimitivesClient,
)
from .session import AgentSession, new_run_id, wrap_openai_response
from .types import (
    DiffResult,
    DiffSegment,
    LcpMatch,
    LogprobEncoding,
    LossMask,
    S3ExportResult,
    S3RebuildResult,
    StepInput,
    StepRole,
    TokenizerSpec,
    ToolCallSpan,
)

from .workflows import Corpus, MaxQ, Run


def capture(prefix="agents", *, spool=None, model_client=None):
    """Record one episode from installed model and tool clients."""
    from ._capture import capture as start

    return start(prefix, spool=spool, model_client=model_client)


# Public submodules imported on first attribute access (`import maxq` then `maxq.chat.messages(run)`), so that
# `import maxq` itself does not load them.
_SUBMODULES = frozenset(("chat", "spans", "training"))
_LAZY_TRAINING = frozenset(("TrainingPlan", "HistoryTrainingPlan", "HistoryTrainingCollection"))


def __getattr__(name):
    if name in _SUBMODULES:
        import importlib

        return importlib.import_module(f"{__name__}.{name}")
    if name in _LAZY_TRAINING:
        from . import training

        return getattr(training, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | _SUBMODULES | _LAZY_TRAINING)


__version__ = "0.1.0"
__all__ = [
    "capture",
    "AttrFilter",
    "FilterOp",
    "RunStatus",
    "RunRecord",
    "RunMeta",
    "__version__",
    "open",
    "MaxQ",
    "Corpus",
    "Run",
    "MaxQClient",
    "AdvantageRecomputeGroupStat",
    "AdvantageRecomputeReport",
    "AdvantageRecomputeRun",
    "EntropyForkCandidate",
    "EntropyForkMineReport",
    "PackBudgetStats",
    "PrimitivesClient",
    "AgentSession",
    "MaxQTrainingDataset",
    "ReplayBuffer",
    "encode_mqcg_bin",
    "encode_mqin_v1",
    "encode_mqin_v2",
    "OtelSpanExporter",
    "otel_to_tcg_sessions",
    "wrap_openai_response",
    "new_run_id",
    "atif_to_tcg_sessions",
    "diff_rebuilt_runs",
    "S3_PREFIX_SEARCH_MAX_TOKENS",
    "TrainingBatch",
    "TrainingPlan",
    "HistoryTrainingPlan",
    "HistoryTrainingCollection",
    "TreePackedBatch",
    "MqtrV3Batch",
    "MqtrV3Header",
    "BlockSparseTreeMask",
    "KvPrefixHints",
    "TopKDistillLogprobs",
    "RolloutCorrConfigV4",
    "RolloutCorrOutputV4",
    "PrefixGroup",
    "MqtrHeader",
    "ZeroCopyBuffer",
    "decode_mqtr",
    "encode_mqtr",
    "encode_mqtr_v2",
    "decode_mqtr_v2",
    "decode_mqtr_v3",
    "parse_mqtr_header",
    "parse_mqtr_v3_header",
    "build_block_sparse_mask",
    "compute_model_kv_sig",
    "kv_prefix_hashes",
    "compute_grpo_advantages",
    "compute_group_advantages",
    "compute_group_advantages_f64",
    "compute_rollout_correction",
    "compute_rollout_correction_v4",
    "MQTR_MAGIC",
    "MQTR_VERSION",
    "MQTR_VERSION_V2",
    "MQTR_VERSION_V3",
    "MQTR_FLAG_TREE_PACKED",
    "MQTR_FLAG_HAS_R3_ROUTING",
    "MQTR_FLAG_BF16_LOGPROBS",
    "MQTR_V3_FLAG_TREE_PACKED",
    "MQTR_V3_FLAG_HAS_R3_ROUTING",
    "MQTR_V3_FLAG_HAS_ISOEXEC",
    "MQTR_V3_FLAG_HAS_REF_LOGPROBS",
    "MQTR_V3_FLAG_HAS_TOPK_DISTILL",
    "MQTR_V3_FLAG_HAS_BLOCK_SPARSE",
    "MQTR_V3_FLAG_HAS_KV_HINTS",
    "MQTR_V3_FLAG_HAS_NODE_ADV_SUM",
    "MQTR_V3_FLAG_HAS_GSPO_RATIOS",
    "MQTR_V3_FLAG_HAS_ROLLOUT_LP64",
    "MQTR_HEADER_LEN",
    "MQTR_V3_HEADER_LEN",
    "MQTR_CHECKSUM_LEN",
    "MQTR_SECTION_ALIGN",
    "MQTR_V3_SECTION_ALIGN",
    "DEFAULT_GRPO_EPS",
    "TokenizerSpec",
    "StepRole",
    "ToolCallSpan",
    "StepInput",
    "LossMask",
    "LogprobEncoding",
    "DiffResult",
    "DiffSegment",
    "LcpMatch",
    "S3RebuildResult",
    "S3ExportResult",
    "DEFAULT_ATIF_SCHEMA_VERSION",
    "ATIF_SCHEMA_PREFIX",
    "AtifSource",
    "atif_message_to_plain_text",
    "RebuiltModelInput",
    "TokenProvenance",
    "AtifAgent",
    "AtifToolCall",
    "AtifObservationResult",
    "AtifStep",
    "AtifTrajectory",
    "MaxQError",
    "AuthError",
    "BucketError",
    "PermissionError",
    "MaxQPermissionError",
    "TokenizerMismatchError",
    "IndexBackpressureError",
    "RateLimitedError",
    "NotFoundError",
    "InvalidInputError",
    "QuotaExceededError",
    "AlreadyExistsError",
    "BranchPinnedError",
    "LegalHoldError",
    "IntegrityError",
    "CorruptionError",
    "TransportError",
]
