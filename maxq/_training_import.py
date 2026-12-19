"""Token-exact import of one trainer example, independent of any tokenizer implementation."""

from __future__ import annotations

from collections.abc import Mapping

from .errors import _chk, InvalidInputError
from .types import StepInput, StepRole, TokenizerSpec


_MAX_F32 = float.fromhex("0x1.fffffep+127")


def _values(row, key):
    try:
        value = row[key]
        if hasattr(value, "tolist"):
            value = value.tolist()
        _chk(not isinstance(value, (str, bytes, Mapping)), f"expected vector: {key}")
        return list(value)
    except (KeyError, TypeError) as exc:
        raise InvalidInputError(f"expected vector: {key}") from exc


def _number(value):
    _chk(type(value) in (int, float) and -_MAX_F32 <= value <= _MAX_F32, "expected finite f32")
    return float(value)


def _ids(row, key, spec):
    ids = _values(row, key)
    limit = spec.vocab_size or 1 << 32
    _chk(all(type(v) is int and 0 <= v < limit for v in ids), f"invalid token in {key}")
    return ids


def _bits(row, key, n, default):
    flags = _values(row, key) if key in row else [default] * n
    _chk(len(flags) == n and all(type(x) in (int, bool) and x in (0, 1) for x in flags), f"invalid {key}")
    return flags


def _steps(row, layout, spec):
    if layout == "split":
        prompt = _ids(row, "prompt_ids", spec)
        if prompt:
            yield StepInput(StepRole.USER, prompt, loss_mask=[0] * len(prompt))
    tokens = _ids(row, "response_ids" if layout == "split" else "tokens", spec)
    n = len(tokens)
    _chk(n, "missing target tokens")
    if layout == "masked":
        labels = _values(row, "masks")
        _chk(
            len(labels) == n and all(type(x) is int and x in (-100, t) for x, t in zip(labels, tokens)),
            "masks must contain the token or -100",
        )
        loss = [int(x != -100) for x in labels]
    else:
        _chk(layout == "split" or "loss_mask" in row, "missing loss_mask")
        loss = _bits(row, "loss_mask", n, 1)
    key = "inference_logprobs" if "inference_logprobs" in row else "logprobs"
    probs = [_number(v) for v in _values(row, key)] if key in row else None
    _chk(probs is None or len(probs) == n, "logprobs must be aligned with target tokens")
    present = _bits(row, "has_logprobs", n, int(probs is not None))
    if probs is None:
        _chk(not any(present), "missing logprobs")
    else:
        _chk(all(p or v == 0 for p, v in zip(present, probs)), "nonzero logprob marked absent")
    # Records encode probability presence per step, not per token.
    start = 0
    for end in range(1, n + 1):
        if end == n or present[end] != present[start]:
            yield StepInput(
                StepRole.ASSISTANT,
                tokens[start:end],
                loss_mask=loss[start:end],
                logprobs=probs[start:end] if present[start] else None,
            )
            start = end


def import_sample(client, prefix, row, *, layout, model_id, tokenizer, run_id=None, dataset="training"):
    """Store one aligned, masked or split sample as a new closed run. No text fallback."""
    _chk(isinstance(tokenizer, TokenizerSpec) and isinstance(row, Mapping), "expected tokenizer and sample mapping")
    _chk(layout in ("aligned", "masked", "split"), "expected token sample layout")
    for a, b in (("inference_logprobs", "logprobs"), ("reward", "scores"), ("advantage", "advantages")):
        _chk(a not in row or b not in row, f"ambiguous {a} and {b}")
    _chk("loss_mask" not in row if layout == "masked" else "masks" not in row, "unexpected mask layout")
    _chk(
        "tokens" not in row if layout == "split" else not {"prompt_ids", "response_ids"}.intersection(row),
        "unexpected token layout",
    )
    tags = {"training_layout": layout, "logged_ids": True}
    for key in ("advantage", "advantages"):
        if key in row:
            tags["source_advantage"] = _number(row[key])
    reward = row.get("reward", row.get("scores"))
    return client.create_run(
        prefix,
        model_id,
        tokenizer,
        run_id=run_id,
        dataset=dataset,
        tags=tags,
        initial_steps=list(_steps(row, layout, tokenizer)),
        status="Succeeded",
        total_reward=None if reward is None else _number(reward),
    )
