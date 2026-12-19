"""Map-style trainer adapters. A sample owns no network client or mutable sampler cursor."""

from __future__ import annotations

from .errors import _chk


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError("install the torch extra to load tensors") from exc
    return torch


def _tensors(step, prompt):
    torch = _torch()

    def tensor(view, dtype):
        if not len(view):
            return torch.empty(0, dtype=dtype)
        _chk(not view.readonly, "a writable backing buffer is required to borrow tensors")
        return torch.frombuffer(view, dtype=dtype)

    def ids(view):
        out = tensor(view, torch.int32)
        _chk(not len(out) or out.min().item() >= 0, "token id exceeds signed int32")
        return out

    return dict(
        prompt_ids=ids(prompt),
        input_ids=ids(step.input_ids),
        loss_mask=tensor(step.loss_mask, torch.uint8),
        logprobs=tensor(step.logprobs, torch.float32),
        has_logprobs=tensor(step.has_logprobs, torch.uint8),
        rewards=tensor(step.rewards, torch.float32),
        advantages=tensor(step.advantages, torch.float32),
    )


def _row(step, layout, decode):
    prompt = step.prompt_ids
    if layout == "torch":
        return _tensors(step, prompt)
    if layout == "text":
        return dict(prompt=decode(prompt.tolist()), completion=decode(step.input_ids.tolist()))
    if layout == "split":
        return dict(
            prompt_ids=prompt,
            response_ids=step.input_ids,
            logprobs=step.logprobs,
            has_logprobs=step.has_logprobs,
            loss_mask=step.loss_mask,
            advantage=step.advantages[0],
        )
    if layout == "masked":
        return dict(
            tokens=step.input_ids,
            masks=[v if m else -100 for v, m in zip(step.input_ids, step.loss_mask)],
            scores=step.reward,
            inference_logprobs=step.logprobs,
            has_logprobs=step.has_logprobs,
            advantages=step.advantages[0],
        )
    return dict(
        tokens=step.input_ids,
        logprobs=step.logprobs,
        has_logprobs=step.has_logprobs,
        loss_mask=step.loss_mask,
        reward=step.reward,
    )


class Samples:
    """Map over the remaining shard. Checkpoint the delivered row, not an asynchronous worker's read position."""

    def __init__(self, epoch, layout, decode):
        _chk(layout in ("torch", "text", "split", "masked", "aligned"), "invalid sample layout")
        _chk(layout != "text" or callable(decode), "supply the original tokenizer's decode function")
        self.layout = layout
        self.decode = decode
        self.snapshot = epoch.snapshot
        self._order = epoch._order[epoch._pos :]
        self._checkpoint = epoch.checkpoint()

    def __len__(self):
        return len(self._order)

    def __getitem__(self, index):
        pos = self._order[index]
        step = self.snapshot[pos]
        return _row(step, self.layout, self.decode)

    def checkpoint(self, consumed):
        _chk(type(consumed) is int and 0 <= consumed <= len(self), "invalid consumption count")
        return {**self._checkpoint, "position": self._checkpoint["position"] + consumed}

    def loader(self, *, workers=0):
        _chk(self.layout == "torch", "use the torch sample layout for tensor loading")
        return _torch().utils.data.DataLoader(self, batch_size=None, num_workers=workers)
