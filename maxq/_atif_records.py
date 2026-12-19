"""Lossless ATIF documents attached to editable records, not the graph projection."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from enum import Enum

from .errors import IntegrityError, NotFoundError, _chk
from .types import StepInput, TokenizerSpec, ToolCallSpan


def _document(source):
    from .atif import AtifTrajectory

    if isinstance(source, bytes):
        source = source.decode("utf-8")
    raw = (
        source
        if isinstance(source, str)
        else json.dumps(source, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    )
    data = json.loads(raw)
    AtifTrajectory.from_dict(data).validate()
    for step in data["steps"]:
        m = step.get("metrics") or {}
        for field in ("prompt_token_ids", "completion_token_ids"):
            values = m.get(field)
            if values is not None:
                _chk(
                    isinstance(values, list) and all(type(t) is int and 0 <= t < 2**32 for t in values),
                    "invalid ATIF ids",
                )
        lp = m.get("logprobs")
        if lp is not None and m.get("completion_token_ids") is not None:
            _chk(len(lp) == len(m["completion_token_ids"]), "ATIF logprob count mismatch")
    return raw, data


def _id(session):
    from .otel import _stable_rid

    return _stable_rid("atif:" + session)


def _messages(steps):
    messages = []
    for st in steps:
        role = "assistant" if st["source"] == "agent" else st["source"]
        msg = {"role": role, "content": st.get("message", "")}
        for name in ("reasoning_content", "tool_calls"):
            if name in st:
                msg[name] = st[name]
        messages.append(msg)
        for result in (st.get("observation") or {}).get("results", []):
            call_id = result.get("source_call_id", result.get("tool_call_id"))
            messages.append(
                {
                    "role": "tool" if call_id or role == "assistant" else "user",
                    "tool_call_id": call_id,
                    "content": result.get("content", ""),
                }
            )
    return messages


def _copied(step):
    return step.get("is_copied_context", step.get("copied_context", False))


def _steps(steps, explicit):
    """Project logged prompts as non-training inputs. Never infer ids with a model tokenizer."""
    from .atif import atif_message_to_plain_text

    out = []
    for step in steps:
        metadata = {"atif_step_id": step["step_id"]}
        role = "Assistant" if step["source"] == "agent" else step["source"].title()
        metrics = step.get("metrics") or {}
        prompt = metrics.get("prompt_token_ids") or []
        if prompt:
            out.append(StepInput("User", prompt, timestamp_ns=0, attributes=metadata))
        tokens = metrics.get("completion_token_ids")
        if not explicit:
            text = atif_message_to_plain_text(step.get("message") or "")
            tokens = list(text.encode("utf-8"))
        if not tokens:
            continue
        trainable = explicit and role == "Assistant" and not _copied(step)
        spans = [
            ToolCallSpan(c.get("function_name", c.get("name")), 0, len(tokens), c["tool_call_id"])
            for c in step.get("tool_calls") or ()
        ]
        out.append(
            StepInput(
                role,
                tokens,
                timestamp_ns=0,
                attributes=metadata,
                tool_calls=spans,
                loss_mask=[int(trainable)] * len(tokens),
                logprobs=metrics.get("logprobs") if explicit else None,
            )
        )
    return out


def _has_ids(steps):
    return any(
        (st.get("metrics") or {}).get(k) is not None
        for st in steps
        for k in ("prompt_token_ids", "completion_token_ids")
    )


class TokenProvenance(str, Enum):
    EXACT_INFERENCE_IDS = "exact_inference_ids"
    SYNTHESIZED = "synthesized"


@dataclass
class RebuiltModelInput:
    run_id: str
    session_id: str
    at_step_id: int
    model_name: str
    tokenizer: TokenizerSpec
    context_window_start_step: int
    token_provenance: TokenProvenance | None
    prompt_token_count: int | None
    prompt_token_ids: list[int] | None
    messages: list[dict[str, Any]]
    tool_definitions: Any

    def verify_against_logged_prompt(self, logged):
        _chk(self.prompt_token_ids == list(logged), "logged prompt mismatch", IntegrityError)


class AtifRecords:
    def record_atif(self, prefix, trajectory, tokenizer=None, *, parent=None):
        """Keep the original UTF-8 JSON alongside the token projection, including unknown fields."""
        raw, data = _document(trajectory)
        session = data["session_id"]
        explicit = _has_ids(data["steps"]) if parent is None else parent.tags["logged_ids"]
        _chk(not explicit or tokenizer is not None, "supply the tokenizer of the logged ids")
        steps = _steps(data["steps"], explicit)
        lineage = {}
        if parent is not None:
            lineage = {
                "parent_run_id": parent.run_id,
                "fork_step_idx": len(steps) - 1 if steps else None,
                "fork_token_offset": None if steps else 0,
            }
        return self.create_run(
            prefix,
            data["agent"].get("model_name") or data["agent"]["name"],
            tokenizer if explicit else TokenizerSpec.standard("utf8-bytes", 256),
            run_id=_id(session),
            tags={"session_id": session, "logged_ids": explicit},
            dataset="atif",
            total_reward=(data.get("extra") or {}).get("reward"),
            initial_steps=steps,
            atif=raw,
            **lineage,
        )

    def lookup_atif_session(self, prefix, session_id):
        run = self.get_run(prefix, _id(session_id))
        if run.atif is None or run.tags.get("session_id") != session_id:
            raise NotFoundError("unknown ATIF session")
        return run.run_id

    def export_atif(self, prefix, run_id, *, raw=False):
        source = self.get_run(prefix, run_id).atif
        if source is None:
            raise NotFoundError("no ATIF document for this run")
        return source.encode("utf-8") if raw else json.loads(source)

    def append_atif_step(self, prefix, run_id, step):
        run = self.get_run(prefix, run_id)
        _chk(run.atif is not None, "not an ATIF run")
        data = json.loads(run.atif)
        data["steps"].append(step)
        raw, _ = _document(data)
        explicit = run.tags["logged_ids"]
        _chk(explicit or not _has_ids([step]), "cannot mix byte projection and inference ids")
        return self.append_steps(
            prefix, run_id, _steps([step], explicit), run.tokenizer, revision=run.revision, atif=raw
        )

    def fork_atif_from_step(self, prefix, run_id, at_step_id, new_session_id):
        run = self.get_run(prefix, run_id)
        _chk(run.atif is not None, "not an ATIF run")
        data = json.loads(run.atif)
        _chk(
            type(at_step_id) is int and 0 <= at_step_id <= len(data["steps"]) and new_session_id != data["session_id"],
            "invalid ATIF branch",
        )
        data.update(session_id=new_session_id, steps=data["steps"][:at_step_id])
        data.pop("final_metrics", None)
        if isinstance(data.get("extra"), dict):
            data["extra"].pop("reward", None)
        return self.record_atif(prefix, data, run.tokenizer, parent=run)

    def rebuild_model_input(self, prefix, run_id, step_id, *, include_tokens=True):
        run = self.get_run(prefix, run_id)
        _chk(run.atif is not None, "not an ATIF run")
        data = json.loads(run.atif)
        steps = data["steps"]
        _chk(type(step_id) is int and 1 <= step_id <= len(steps) + 1, "invalid ATIF step")
        target = steps[step_id - 1] if step_id <= len(steps) else {}
        prompt = (target.get("metrics") or {}).get("prompt_token_ids")
        start = target.get("context_window_start_step", 1)
        _chk(type(start) is int and 1 <= start <= step_id, "invalid ATIF window")
        window = steps[start - 1 : step_id - 1]
        if prompt == []:
            window = []
        elif start > 1 and prompt and steps[0]["source"] == "system":
            first = (steps[0].get("metrics") or {}).get("completion_token_ids")
            copied = _copied(target) or any(_copied(x) for x in window)
            if first and not copied and not any(x["source"] == "system" for x in steps[1 : step_id - 1]):
                if prompt[: len(first)] == first:
                    window = [steps[0], *window]
        provenance = TokenProvenance.EXACT_INFERENCE_IDS if prompt is not None else None
        if not run.tags["logged_ids"]:
            prompt = [t for st in _steps(window, False) for t in st.tokens]
            provenance = TokenProvenance.SYNTHESIZED
        return RebuiltModelInput(
            run.run_id,
            data["session_id"],
            step_id,
            target.get("model_name") or run.model_id,
            run.tokenizer,
            start,
            provenance,
            len(prompt) if prompt is not None else None,
            prompt if include_tokens else None,
            _messages(window),
            target.get("tool_definitions", data["agent"].get("tool_definitions")),
        )
