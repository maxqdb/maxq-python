"""Async publication of immutable, individually addressable runs and step events."""

import asyncio
import struct
import uuid
from typing import NamedTuple

from .dataset import _role_u8, _tok_bytes, encode_mqin_v2
from .errors import _chk
from .types import parse_run_id_u128

_HEADER = b"MQIN\x02\0\0\0\0\0\0\0"
_PLAIN_STEP = struct.Struct("<BBI").pack


class StepReceipt(NamedTuple):
    run_id: str
    group_size: int
    group_bytes: int
    group_requests: int


class _Pool:
    _group_limit = 4 << 20
    _whole_runs = False
    _service_batch = False
    _wide = False
    _max_members = 128

    def __init__(self, client, prefix, dataset):
        self._client = client
        self._prefix = prefix
        _chk(isinstance(dataset, str) and 0 < len(dataset.encode()) <= 65535, "invalid step dataset")
        self._dataset = dataset
        self._loop = None
        self._queue = []
        self._body = bytearray(_HEADER)
        self._pending = 0
        self._outstanding = 0
        self._ids = set()
        self._scheduled = False

    def _submit(self, rid, head, data):
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        _chk(self._loop is loop, "a step pool belongs to one event loop")
        _chk(self._outstanding < 32768, "step pool full: await outstanding records")
        charge = len(head) + len(data)
        _chk(charge + len(_HEADER) <= self._group_limit, "record exceeds the group limit")
        _chk(self._pending + charge <= 128 << 20, "step pool full: await outstanding records")
        if rid in self._ids or len(self._body) + charge > self._group_limit:
            self._send()
        future = loop.create_future()
        self._queue.append((str(rid), future))
        self._ids.add(rid)
        # Snapshot mutable tokens before yielding to the caller, directly into
        # the outgoing body. No second copy of every in-flight event.
        self._body.extend(head)
        self._body.extend(data)
        self._pending += charge
        self._outstanding += 1
        del head, data
        if len(self._queue) == self._max_members:
            self._send()
        elif not self._scheduled:
            self._scheduled = True
            loop.call_soon(self._drain)
        return future

    def _drain(self):
        self._scheduled = False
        if self._queue:
            self._send()

    def _send(self):
        batch, self._queue = self._queue, []
        self._ids.clear()
        body, self._body = self._body, bytearray(_HEADER)
        charge = len(body) - len(_HEADER)
        struct.pack_into("<I", body, 8, len(batch))

        def done(result):
            self._pending -= charge
            self._outstanding -= len(batch)
            try:
                reply = result.result()
                codecs = ("mqdg-v1",) if self._whole_runs else ("mqdg-v1", "mqdg-v3")
                if self._wide:
                    codecs = ("mqdg-v3",)
                _chk(reply.get("codec") in codecs and reply.get("group_size") == len(batch), "bad group receipt")
                size = int(reply["s3_total_bytes"])
                requests = int(reply["commit_s3_requests"])
            except (Exception, asyncio.CancelledError) as exc:
                for _, future in batch:
                    if not future.done():
                        future.set_exception(exc)
            else:
                for rid, future in batch:
                    if not future.done():
                        future.set_result(StepReceipt(rid, len(batch), size, requests))

        query = dict(prefix=self._prefix, atomic_group="true", build_search="false", append="true", compact="false")
        if self._wide:
            query["wide_steps"] = "true"
        if self._service_batch:
            query["service_batch"] = "true"
        if self._whole_runs:
            query["whole_runs"] = "true"
        else:
            query["packed_steps"] = "true"
        try:
            pending = self._loop.run_in_executor(None, self._client._ingest_mqin_body, body, query, "off")
        except Exception as exc:
            pending = self._loop.create_future()
            pending.set_exception(exc)
        pending.add_done_callback(done)


class StepPool(_Pool):
    """One SDK client, event loop, namespace and dataset. No background durability queue.

    Each (stream_id, sequence) names a single immutable event. Never reuse it
    for different data. Retry identical events on an uncertain result, even
    after restart or with a different set of neighbours. Each event is a
    one-step catalog run; this is not the mutable AgentSession API.
    """

    def __init__(self, client, prefix, dataset, *, service_batch=False, wide=False):
        super().__init__(client, prefix, dataset)
        if wide:
            _chk(not service_batch, "wide steps require a single server")
            self._wide = True
            self._max_members = 1024
        if service_batch:
            self._service_batch = True
            self._group_limit = 32 << 20
            self._max_members = 16384
        # MQIN v2: no run flags, dataset, empty model, a single step.
        name = dataset.encode()
        self._plain = struct.pack("<HH", 0, len(name)) + name + struct.pack("<HI", 0, 1)

    @staticmethod
    def _uuid(stream_id, sequence):
        _chk(type(sequence) is int and 0 <= sequence < 1 << 64, "expected an unsigned step sequence")
        return uuid.uuid5(uuid.UUID(int=parse_run_id_u128(stream_id)), f"maxq:step:v1:{sequence}")

    @staticmethod
    def event_id(stream_id, sequence):
        return str(StepPool._uuid(stream_id, sequence))

    def _parts(self, rid, role, tokens, loss_mask, logprobs, reward):
        if loss_mask is None and logprobs is None and reward is None:
            count, data = _tok_bytes(tokens)
            _chk(count < 1 << 20, "step exceeds the 4 MiB group limit")
            return rid.bytes + self._plain + _PLAIN_STEP(_role_u8(role), 0, count), data
        _chk(not self._wide, "wide steps do not support training sidecars")
        # Training sidecars share the general codec's validation and bit packing.
        step = dict(role=role, tokens=tokens, loss_mask=loss_mask, logprobs=logprobs)
        run = dict(run_id=rid, dataset=self._dataset, steps=[step], reward=reward)
        wire, _ = encode_mqin_v2([run])
        return b"", memoryview(wire)[len(_HEADER) :]

    async def record(self, stream_id, sequence, role, tokens, *, loss_mask=None, logprobs=None, reward=None):
        """Return a StepReceipt only after the server publishes the containing group."""
        rid = self._uuid(stream_id, sequence)
        head, data = self._parts(rid, role, tokens, loss_mask, logprobs, reward)
        _chk(len(_HEADER) + len(head) + len(data) <= 4 << 20, "step exceeds the 4 MiB group limit")
        future = self._submit(rid, head, data)
        del head, data
        return await future


class RunPool(_Pool):
    """Coalesce independent whole runs on one event loop. Supply stable, distinct run IDs.

    A receipt means the group was published, not merely staged. Retry only the
    same run under the same ID. Not for editable runs or conditional creates.
    """

    _group_limit = 32 << 20
    _whole_runs = True

    async def commit(self, run):
        """Commit an MQIN v2 rollout mapping, including all its steps and training sidecars."""
        _chk(run.get("run_id") is not None, "run pool requires an explicit run_id")
        _chk(run.get("parent_run_id") is None, "expected a self-contained run")
        wire, ids = encode_mqin_v2([run], dataset=self._dataset)
        future = self._submit(uuid.UUID(ids[0]), b"", memoryview(wire)[len(_HEADER) :])
        del wire
        return await future
