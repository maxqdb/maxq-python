"""Trajectory-native database primitives client mixin for MaxQClient (pure Python stdlib)."""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .errors import _chk

from .mqtr import (
    DEFAULT_GRPO_EPS,
    MQTR_MAGIC,
    MQTR_VERSION_V3,
    MqtrV3Batch,
    TreePackedBatch,
    decode_mqtr_v2,
    decode_mqtr_v3,
)
from .types import RunIdLike, run_id_to_path


def _hdr_int(hdrs: dict[str, str], name: str, default: int = 0) -> int:
    raw = hdrs.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _hdr_float(hdrs: dict[str, str], name: str, default: float = 0.0) -> float:
    raw = hdrs.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class PackBudgetStats:
    """Header-reported metrics for a token-budgeted TreePack MQTR frame."""

    tree_nodes: int
    flat_tokens: int
    dedup_ratio: float
    packed_runs: int
    remaining_runs: int
    total_frames: int
    frame_idx: int
    max_tree_nodes: int
    s3_requests: int
    s3_bytes_read: int
    server_us: int
    wall_ms: float
    wire_bytes: int


@dataclass(frozen=True)
class AdvantageRecomputeGroupStat:
    """Per-group summary statistics from s3_advantage_recompute."""

    group_id: int
    run_count: int
    raw_mean: float
    shaped_mean: float
    shaped_std: float
    dropped_zero_var: bool

    @classmethod
    def from_wire_dict(cls, data: Mapping[str, Any]) -> AdvantageRecomputeGroupStat:
        return cls(
            group_id=int(data["group_id"]),
            run_count=int(data["run_count"]),
            raw_mean=float(data["raw_mean"]),
            shaped_mean=float(data["shaped_mean"]),
            shaped_std=float(data["shaped_std"]),
            dropped_zero_var=bool(data["dropped_zero_var"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "group_id": self.group_id,
            "run_count": self.run_count,
            "raw_mean": self.raw_mean,
            "shaped_mean": self.shaped_mean,
            "shaped_std": self.shaped_std,
            "dropped_zero_var": self.dropped_zero_var,
        }


@dataclass(frozen=True)
class AdvantageRecomputeRun:
    """Per-run shaped reward and exact advantage from s3_advantage_recompute."""

    run_id: str
    group_id: int
    raw_reward: float
    shaped_reward: float
    advantage: float
    total_tokens: int

    @classmethod
    def from_wire_dict(cls, data: Mapping[str, Any]) -> AdvantageRecomputeRun:
        return cls(
            run_id=str(data["run_id"]),
            group_id=int(data["group_id"]),
            raw_reward=float(data["raw_reward"]),
            shaped_reward=float(data["shaped_reward"]),
            advantage=float(data["advantage"]),
            total_tokens=int(data["total_tokens"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "group_id": self.group_id,
            "raw_reward": self.raw_reward,
            "shaped_reward": self.shaped_reward,
            "advantage": self.advantage,
            "total_tokens": self.total_tokens,
        }


@dataclass(frozen=True)
class AdvantageRecomputeReport:
    """Result report from s3_advantage_recompute."""

    estimator: str
    groups: tuple[AdvantageRecomputeGroupStat, ...]
    runs: tuple[AdvantageRecomputeRun, ...]
    total_runs: int
    kept_runs: int
    dropped_zero_var_runs: int
    global_mean: float
    global_std: float
    s3_requests: int
    s3_bytes_read: int
    wall_us: int
    access_path: str
    prefix: str = ""
    server_us: int = 0
    wall_ms: float = 0.0

    @classmethod
    def from_wire_dict(cls, data: Mapping[str, Any]) -> AdvantageRecomputeReport:
        return cls(
            estimator=str(data["estimator"]),
            groups=tuple(AdvantageRecomputeGroupStat.from_wire_dict(g) for g in data.get("groups", ())),
            runs=tuple(AdvantageRecomputeRun.from_wire_dict(r) for r in data.get("runs", ())),
            total_runs=int(data["total_runs"]),
            kept_runs=int(data["kept_runs"]),
            dropped_zero_var_runs=int(data["dropped_zero_var_runs"]),
            global_mean=float(data["global_mean"]),
            global_std=float(data["global_std"]),
            s3_requests=int(data.get("s3_requests", 0)),
            s3_bytes_read=int(data.get("s3_bytes_read", 0)),
            wall_us=int(data.get("wall_us", 0)),
            access_path=str(data.get("access_path", "")),
            prefix=str(data.get("prefix", "")),
            server_us=int(data.get("server_us", 0)),
            wall_ms=float(data.get("wall_ms", 0.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimator": self.estimator,
            "groups": [g.to_dict() for g in self.groups],
            "runs": [r.to_dict() for r in self.runs],
            "total_runs": self.total_runs,
            "kept_runs": self.kept_runs,
            "dropped_zero_var_runs": self.dropped_zero_var_runs,
            "global_mean": self.global_mean,
            "global_std": self.global_std,
            "s3_requests": self.s3_requests,
            "s3_bytes_read": self.s3_bytes_read,
            "wall_us": self.wall_us,
            "access_path": self.access_path,
            "prefix": self.prefix,
            "server_us": self.server_us,
            "wall_ms": self.wall_ms,
        }


@dataclass(frozen=True)
class EntropyForkCandidate:
    """High-surprise / high-branching-entropy fork coordinate from s3_entropy_fork_mine."""

    run_id: str
    group_id: int
    step_idx: int
    token_pos: int
    token_id: int
    mean_nll: float
    branch_entropy: float
    children_count: int
    descendant_runs: int
    reward_spread: float
    fork_score: float

    @classmethod
    def from_wire_dict(cls, data: Mapping[str, Any]) -> EntropyForkCandidate:
        return cls(
            run_id=str(data["run_id"]),
            group_id=int(data["group_id"]),
            step_idx=int(data["step_idx"]),
            token_pos=int(data["token_pos"]),
            token_id=int(data["token_id"]),
            mean_nll=float(data["mean_nll"]),
            branch_entropy=float(data["branch_entropy"]),
            children_count=int(data["children_count"]),
            descendant_runs=int(data["descendant_runs"]),
            reward_spread=float(data["reward_spread"]),
            fork_score=float(data["fork_score"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "group_id": self.group_id,
            "step_idx": self.step_idx,
            "token_pos": self.token_pos,
            "token_id": self.token_id,
            "mean_nll": self.mean_nll,
            "branch_entropy": self.branch_entropy,
            "children_count": self.children_count,
            "descendant_runs": self.descendant_runs,
            "reward_spread": self.reward_spread,
            "fork_score": self.fork_score,
        }


@dataclass(frozen=True)
class EntropyForkMineReport:
    """Result report from s3_entropy_fork_mine."""

    candidates: tuple[EntropyForkCandidate, ...]
    groups_scanned: int
    runs_scanned: int
    nodes_scanned: int
    s3_requests: int
    s3_bytes_read: int
    wall_us: int
    access_path: str
    prefix: str = ""
    server_us: int = 0
    wall_ms: float = 0.0

    @classmethod
    def from_wire_dict(cls, data: Mapping[str, Any]) -> EntropyForkMineReport:
        return cls(
            candidates=tuple(EntropyForkCandidate.from_wire_dict(c) for c in data.get("candidates", ())),
            groups_scanned=int(data["groups_scanned"]),
            runs_scanned=int(data["runs_scanned"]),
            nodes_scanned=int(data["nodes_scanned"]),
            s3_requests=int(data.get("s3_requests", 0)),
            s3_bytes_read=int(data.get("s3_bytes_read", 0)),
            wall_us=int(data.get("wall_us", 0)),
            access_path=str(data.get("access_path", "")),
            prefix=str(data.get("prefix", "")),
            server_us=int(data.get("server_us", 0)),
            wall_ms=float(data.get("wall_ms", 0.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidates": [c.to_dict() for c in self.candidates],
            "groups_scanned": self.groups_scanned,
            "runs_scanned": self.runs_scanned,
            "nodes_scanned": self.nodes_scanned,
            "s3_requests": self.s3_requests,
            "s3_bytes_read": self.s3_bytes_read,
            "wall_us": self.wall_us,
            "access_path": self.access_path,
            "prefix": self.prefix,
            "server_us": self.server_us,
            "wall_ms": self.wall_ms,
        }


class PrimitivesClient:
    """Mixin adding the 10 trajectory-native database primitives to MaxQClient."""

    def s3_curriculum_band(
        self,
        prefix: str,
        *,
        pass_rate_min: float = 0.0,
        pass_rate_max: float = 1.0,
        reward_threshold: float = 0.5,
        min_reward_std: float = 0.0,
        min_group_size: int = 1,
        policy_min: int | None = None,
        policy_max: int | None = None,
        max_groups: int | None = None,
        include_run_ids: bool = False,
        cold: bool = False,
        zero_ram: bool = False,
    ) -> dict[str, Any]:
        """Select contrastive rollout groups within a pass-rate and variance band without reading token payloads."""
        body: dict[str, Any] = {
            "prefix": prefix,
            "pass_rate_min": float(pass_rate_min),
            "pass_rate_max": float(pass_rate_max),
            "reward_threshold": float(reward_threshold),
            "min_reward_std": float(min_reward_std),
            "min_group_size": int(min_group_size),
            "include_run_ids": bool(include_run_ids),
            "cold": bool(cold),
            "zero_ram": bool(zero_ram),
        }
        if policy_min is not None:
            body["policy_min"] = int(policy_min)
        if policy_max is not None:
            body["policy_max"] = int(policy_max)
        if max_groups is not None:
            body["max_groups"] = int(max_groups)
        return self._post("/v1/s3/primitives/curriculum-band", body, timed=True)

    def s3_tree_values(
        self,
        prefix: str,
        *,
        run_ids: Sequence[RunIdLike] | None = None,
        group_id: int | None = None,
        reward_threshold: float = 0.5,
        top_k_pivots: int = 16,
        min_branch_leaves: int = 2,
        include_node_values: bool = False,
        cold: bool = False,
        zero_ram: bool = False,
    ) -> dict[str, Any]:
        """Compute exact linear-time Monte Carlo value estimates and pivotal decision forks over shared prefixes."""
        body: dict[str, Any] = {
            "prefix": prefix,
            "reward_threshold": float(reward_threshold),
            "top_k_pivots": int(top_k_pivots),
            "min_branch_leaves": int(min_branch_leaves),
            "include_node_values": bool(include_node_values),
            "cold": bool(cold),
            "zero_ram": bool(zero_ram),
        }
        if run_ids is not None:
            body["run_ids"] = [run_id_to_path(r) for r in run_ids]
        if group_id is not None:
            body["group_id"] = int(group_id)
        return self._post("/v1/s3/primitives/tree-values", body, timed=True)

    def s3_policy_frontier(
        self,
        prefix: str,
        *,
        max_policy_lag: int = 0,
        reference_policy: int | None = None,
        pass_rate_min: float | None = None,
        pass_rate_max: float | None = None,
        reward_threshold: float = 0.5,
        max_tokens_per_batch: int = 65536,
        use_tree_tokens: bool = True,
        max_batches: int | None = None,
        cold: bool = False,
        zero_ram: bool = False,
    ) -> dict[str, Any]:
        """Filter stale off-policy rollouts and bin-pack fresh prefix-sharing groups into bounded microbatches."""
        body: dict[str, Any] = {
            "prefix": prefix,
            "max_policy_lag": int(max_policy_lag),
            "reward_threshold": float(reward_threshold),
            "max_tokens_per_batch": int(max_tokens_per_batch),
            "use_tree_tokens": bool(use_tree_tokens),
            "cold": bool(cold),
            "zero_ram": bool(zero_ram),
        }
        if reference_policy is not None:
            body["reference_policy"] = int(reference_policy)
        if pass_rate_min is not None:
            body["pass_rate_min"] = float(pass_rate_min)
        if pass_rate_max is not None:
            body["pass_rate_max"] = float(pass_rate_max)
        if max_batches is not None:
            body["max_batches"] = int(max_batches)
        return self._post("/v1/s3/primitives/policy-frontier", body, timed=True)

    def s3_lineage_tree(
        self,
        prefix: str,
        root_run_id: RunIdLike,
        *,
        max_depth: int = 32,
        include_keyed_forks: bool = True,
        cold: bool = False,
        zero_ram: bool = False,
    ) -> dict[str, Any]:
        """Traverse a run's durable and keyed counterfactual fork DAG with bottom-up branch outcome aggregation."""
        body: dict[str, Any] = {
            "prefix": prefix,
            "root_run_id": run_id_to_path(root_run_id),
            "max_depth": int(max_depth),
            "include_keyed_forks": bool(include_keyed_forks),
            "cold": bool(cold),
            "zero_ram": bool(zero_ram),
        }
        return self._post("/v1/s3/primitives/lineage-tree", body, timed=True)

    def _pack_budget_body(
        self,
        prefix: str,
        *,
        max_tree_nodes: int,
        run_ids: Sequence[RunIdLike] | None,
        group_ids: Sequence[int] | None,
        advantage: str,
        eps: float,
        mqtr_v3: bool,
        block_size: int,
        frame_idx: int,
        plan_only: bool,
        cold: bool,
        zero_ram: bool,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "prefix": prefix,
            "max_tree_nodes": int(max_tree_nodes),
            "advantage": str(advantage),
            "eps": float(eps),
            "mqtr_v3": bool(mqtr_v3),
            "block_size": int(block_size),
            "frame_idx": int(frame_idx),
            "plan_only": bool(plan_only),
            "cold": bool(cold),
            "zero_ram": bool(zero_ram),
        }
        if run_ids is not None:
            body["run_ids"] = [run_id_to_path(r) for r in run_ids]
        if group_ids is not None:
            body["group_ids"] = [int(g) for g in group_ids]
        return body

    def s3_pack_budget(
        self,
        prefix: str,
        *,
        max_tree_nodes: int = 32768,
        run_ids: Sequence[RunIdLike] | None = None,
        group_ids: Sequence[int] | None = None,
        advantage: str = "grpo",
        eps: float = DEFAULT_GRPO_EPS,
        mqtr_v3: bool = True,
        block_size: int = 128,
        frame_idx: int = 0,
        cold: bool = False,
        zero_ram: bool = False,
    ) -> tuple[MqtrV3Batch | TreePackedBatch, PackBudgetStats]:
        """Pack prefix-sharing rollouts into an exact max_tree_nodes-bounded MQTR frame."""
        body = self._pack_budget_body(
            prefix,
            max_tree_nodes=max_tree_nodes,
            run_ids=run_ids,
            group_ids=group_ids,
            advantage=advantage,
            eps=eps,
            mqtr_v3=mqtr_v3,
            block_size=block_size,
            frame_idx=frame_idx,
            plan_only=False,
            cold=cold,
            zero_ram=zero_ram,
        )
        t0 = time.perf_counter()
        _, hdrs, raw = self._request_raw(
            "POST",
            "/v1/s3/primitives/pack-budget",
            json_body=body,
            accept="application/octet-stream",
        )
        wall_ms = (time.perf_counter() - t0) * 1e3
        if len(raw) >= 6 and raw[:4] == MQTR_MAGIC and struct.unpack_from("<H", raw, 4)[0] == MQTR_VERSION_V3:
            batch: MqtrV3Batch | TreePackedBatch = decode_mqtr_v3(raw)
        else:
            batch = decode_mqtr_v2(raw)
        stats = PackBudgetStats(
            tree_nodes=_hdr_int(hdrs, "x-maxq-tree-nodes"),
            flat_tokens=_hdr_int(hdrs, "x-maxq-flat-tokens"),
            dedup_ratio=_hdr_float(hdrs, "x-maxq-dedup-ratio", 1.0),
            packed_runs=_hdr_int(hdrs, "x-maxq-packed-runs"),
            remaining_runs=_hdr_int(hdrs, "x-maxq-remaining-runs"),
            total_frames=_hdr_int(hdrs, "x-maxq-total-frames", 1),
            frame_idx=_hdr_int(hdrs, "x-maxq-frame-idx", frame_idx),
            max_tree_nodes=_hdr_int(hdrs, "x-maxq-max-tree-nodes", max_tree_nodes),
            s3_requests=_hdr_int(hdrs, "x-maxq-s3-requests"),
            s3_bytes_read=_hdr_int(hdrs, "x-maxq-s3-bytes-read"),
            server_us=_hdr_int(hdrs, "x-maxq-server-us"),
            wall_ms=wall_ms,
            wire_bytes=len(raw),
        )
        return batch, stats

    def s3_pack_budget_plan(
        self,
        prefix: str,
        *,
        max_tree_nodes: int = 32768,
        run_ids: Sequence[RunIdLike] | None = None,
        group_ids: Sequence[int] | None = None,
        advantage: str = "grpo",
        eps: float = DEFAULT_GRPO_EPS,
        mqtr_v3: bool = True,
        block_size: int = 128,
        frame_idx: int = 0,
        cold: bool = False,
        zero_ram: bool = False,
    ) -> dict[str, Any]:
        """Compute the exact multi-frame max_tree_nodes packing plan as JSON without encoding MQTR bytes."""
        body = self._pack_budget_body(
            prefix,
            max_tree_nodes=max_tree_nodes,
            run_ids=run_ids,
            group_ids=group_ids,
            advantage=advantage,
            eps=eps,
            mqtr_v3=mqtr_v3,
            block_size=block_size,
            frame_idx=frame_idx,
            plan_only=True,
            cold=cold,
            zero_ram=zero_ram,
        )
        return self._post("/v1/s3/primitives/pack-budget", body, timed=True)

    def s3_prefix_rollup(
        self,
        prefix: str,
        prefix_tokens: Sequence[int],
        *,
        max_runs: int = 100000,
        min_policy_version: int | None = None,
        max_policy_version: int | None = None,
        reward_threshold: float = 0.5,
        cold: bool = False,
        zero_ram: bool = False,
    ) -> dict[str, Any]:
        """Compute cross-step policy-evolution reward, variance, and token-length rollup for a token prefix."""
        body: dict[str, Any] = {
            "prefix": prefix,
            "prefix_tokens": [int(t) for t in prefix_tokens],
            "max_runs": int(max_runs),
            "reward_threshold": float(reward_threshold),
            "cold": bool(cold),
            "zero_ram": bool(zero_ram),
        }
        if min_policy_version is not None:
            body["min_policy_version"] = int(min_policy_version)
        if max_policy_version is not None:
            body["max_policy_version"] = int(max_policy_version)
        return self._post("/v1/s3/prefix-rollup", body, timed=True)

    def s3_importance_audit(
        self,
        prefix: str,
        *,
        run_ids: Sequence[RunIdLike] | None = None,
        group_id: int | None = None,
        policy_version: int | None = None,
        max_runs: int = 100000,
        ref_logprobs_per_run: Sequence[Sequence[float]] | None = None,
        target_policy_version: int | None = None,
        clip_eps: float = 0.2,
        is_cap: float = 10.0,
        cold: bool = False,
        zero_ram: bool = False,
    ) -> dict[str, Any]:
        """Stream stored logprobs in Rust to compute exact f64 off-policy KL/ESS or self-entropy diagnostics."""
        body: dict[str, Any] = {
            "prefix": prefix,
            "max_runs": int(max_runs),
            "clip_eps": float(clip_eps),
            "is_cap": float(is_cap),
            "cold": bool(cold),
            "zero_ram": bool(zero_ram),
        }
        if run_ids is not None:
            body["run_ids"] = [run_id_to_path(r) for r in run_ids]
        if group_id is not None:
            body["group_id"] = int(group_id)
        if policy_version is not None:
            body["policy_version"] = int(policy_version)
        if ref_logprobs_per_run is not None:
            body["ref_logprobs_per_run"] = [[float(v) for v in row] for row in ref_logprobs_per_run]
        if target_policy_version is not None:
            body["target_policy_version"] = int(target_policy_version)
        return self._post("/v1/s3/importance-audit", body, timed=True)

    def s3_kv_schedule(
        self,
        prefix: str,
        *,
        run_ids: Sequence[RunIdLike] | None = None,
        group_id: int | None = None,
        policy_version: int | None = None,
        max_runs: int = 100000,
        num_workers: int = 4,
        kv_block_size: int = 16,
        model_kv_sig_hex: str | None = None,
        include_kv_block_hashes: bool = False,
        cold: bool = False,
        zero_ram: bool = False,
    ) -> dict[str, Any]:
        """Partition rollouts across inference workers via subtree-coherent LPT + Euler-tour DFS for KV reuse."""
        body: dict[str, Any] = {
            "prefix": prefix,
            "max_runs": int(max_runs),
            "num_workers": int(num_workers),
            "kv_block_size": int(kv_block_size),
            "include_kv_block_hashes": bool(include_kv_block_hashes),
            "cold": bool(cold),
            "zero_ram": bool(zero_ram),
        }
        if run_ids is not None:
            body["run_ids"] = [run_id_to_path(r) for r in run_ids]
        if group_id is not None:
            body["group_id"] = int(group_id)
        if policy_version is not None:
            body["policy_version"] = int(policy_version)
        if model_kv_sig_hex is not None:
            body["model_kv_sig_hex"] = str(model_kv_sig_hex)
        return self._post("/v1/s3/kv-schedule", body, timed=True)

    def s3_advantage_recompute(
        self,
        prefix: str,
        *,
        estimator: str = "grpo",
        length_penalty: float = 0.0,
        kl_beta: float = 0.0,
        reward_clip_min: float | None = None,
        reward_clip_max: float | None = None,
        eps: float = 1e-6,
        drop_zero_var: bool = True,
        group_ids: Sequence[int] | None = None,
        datasets: Sequence[str] | None = None,
        policy_min: int | None = None,
        policy_max: int | None = None,
        max_runs: int = 100_000,
        cold: bool = False,
        zero_ram: bool = False,
    ) -> AdvantageRecomputeReport:
        """Recompute exact GRPO / Dr.GRPO / RLOO / Reinforce++ advantages with in-storage reward shaping."""
        body: dict[str, Any] = {
            "prefix": prefix,
            "estimator": str(estimator),
            "length_penalty": float(length_penalty),
            "kl_beta": float(kl_beta),
            "eps": float(eps),
            "drop_zero_var": bool(drop_zero_var),
            "max_runs": int(max_runs),
            "cold": bool(cold),
            "zero_ram": bool(zero_ram),
        }
        if reward_clip_min is not None:
            body["reward_clip_min"] = float(reward_clip_min)
        if reward_clip_max is not None:
            body["reward_clip_max"] = float(reward_clip_max)
        if group_ids is not None:
            body["group_ids"] = [int(g) for g in group_ids]
        if datasets is not None:
            _chk(not isinstance(datasets, str), "datasets must be a sequence of dataset ids")
            body["datasets"] = [str(d) for d in datasets]
        if policy_min is not None:
            body["policy_min"] = int(policy_min)
        if policy_max is not None:
            body["policy_max"] = int(policy_max)
        resp = self._post("/v1/s3/primitives/advantage-recompute", body, timed=True)
        return AdvantageRecomputeReport.from_wire_dict(resp)

    def s3_entropy_fork_mine(
        self,
        prefix: str,
        *,
        group_ids: Sequence[int] | None = None,
        datasets: Sequence[str] | None = None,
        top_k: int = 32,
        min_nll: float = 0.0,
        min_branch_children: int = 1,
        alpha_surprise: float = 0.5,
        alpha_branch_entropy: float = 0.35,
        alpha_reward_spread: float = 0.15,
        max_runs: int = 10_000,
        cold: bool = False,
        zero_ram: bool = False,
    ) -> EntropyForkMineReport:
        """Mine top-K high-surprise and high-branching-entropy fork coordinates over stored rollout prefix trees."""
        body: dict[str, Any] = {
            "prefix": prefix,
            "top_k": int(top_k),
            "min_nll": float(min_nll),
            "min_branch_children": int(min_branch_children),
            "alpha_surprise": float(alpha_surprise),
            "alpha_branch_entropy": float(alpha_branch_entropy),
            "alpha_reward_spread": float(alpha_reward_spread),
            "max_runs": int(max_runs),
            "cold": bool(cold),
            "zero_ram": bool(zero_ram),
        }
        if group_ids is not None:
            body["group_ids"] = [int(g) for g in group_ids]
        if datasets is not None:
            _chk(not isinstance(datasets, str), "datasets must be a sequence of dataset ids")
            body["datasets"] = [str(d) for d in datasets]
        resp = self._post("/v1/s3/primitives/entropy-fork-mine", body, timed=True)
        return EntropyForkMineReport.from_wire_dict(resp)
