"""Process-local instrumentation with a private, replayable event journal."""

import atexit
import functools
import hashlib
import importlib.machinery
import inspect
import json
import os
from pathlib import Path
import sys
import threading
import time
import warnings

from . import chat
from ._records import RunStatus
from .client import MaxQClient
from .errors import IntegrityError, InvalidInputError, NotFoundError
from .session import new_run_id, _parse_vllm_tid


_TARGETS = {
    "openai.resources.chat.completions.completions": ("Completions", "create"),
    "openai.resources.responses.responses": ("Responses", "create"),
    "anthropic.resources.messages.messages": ("Messages", "create"),
    "langchain_core.tools.base": ("BaseTool", "run", "arun"),
}
_active = None


def _json(obj):
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json", exclude_unset=True)
    raise TypeError(f"Unsupported captured type: {type(obj).__name__}")


def _encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"), default=_json).encode()


def _unchanged(a, b):
    # Compare only JSON builtins. Never trust a caller-owned object by identity, or
    # collapse 1, True and 1.0. Key order can matter to a model template.
    if type(a) is not type(b):
        return False
    if type(a) is dict:
        return len(a) == len(b) and all(type(k) is str and k == j and _unchanged(a[k], b[j]) for k, j in zip(a, b))
    if type(a) is list:
        return len(a) == len(b) and all(_unchanged(i, j) for i, j in zip(a, b))
    if type(a) is float:
        return a.hex() == b.hex()
    return (a is None or type(a) in (str, int, bool)) and a == b


def _message(item):
    if item.get("type") == "function_call_output":
        return dict(role="tool", tool_call_id=item.get("call_id"), content=item["output"])
    if item.get("type") == "function_call":
        call = dict(id=item.get("call_id"), function=dict(name=item["name"], arguments=item.get("arguments")))
        return dict(role="assistant", tool_calls=[call])
    if "role" not in item:
        return dict(role="environment", content=item)
    return item


def _turns(event):
    kind = event["kind"]
    data = event["data"]
    if kind == "request":
        rows = data.get("messages", data.get("input", []))
        if isinstance(rows, str):
            rows = [dict(role="user", content=rows)]
        system = data.get("system", data.get("instructions"))
        head = [] if system is None else [dict(role="system", content=system)]
        return head + [_message(m) for m in rows]
    if kind == "response":
        if "choices" in data:
            return [choice["message"] for choice in data["choices"]]
        if "output" in data:
            return [_message(m) for m in data["output"]]
        blocks = data.get("content", [])
        msg = dict(role="assistant", content=blocks)
        calls = [
            dict(id=b.get("id"), name=b["name"], arguments=b.get("input"))
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "tool_use"
        ]
        if calls:
            msg["tool_calls"] = calls
        return [msg]
    if kind == "tool":
        if isinstance(data, dict) and data.get("type") == "tool" and "tool_call_id" in data and "content" in data:
            return [dict(role="tool", tool_call_id=data["tool_call_id"], content=data["content"])]
        return [dict(role="tool", tool_call_id=event.get("call_id"), content=data)]
    return [dict(role="environment", content=data)]


def _same_turn(left, right):
    if left == right:
        return True
    # Tool wrappers and message serializers may differ on omitted optional fields.
    return {k: v for k, v in left.items() if v is not None} == {k: v for k, v in right.items() if v is not None}


def _provider_fields(choice):
    attrs = {}
    probs = choice.get("logprobs") or {}
    if isinstance(probs, list):
        probs = {"token_logprobs": probs}
    content = probs.get("content") or []
    candidates = [choice.get("token_ids"), probs.get("token_ids")]
    if probs.get("tokens"):
        candidates.append([_parse_vllm_tid(t) for t in probs["tokens"]])
    if content:
        candidates.append([_parse_vllm_tid(t.get("token_id", t.get("token"))) for t in content])
    for ids in candidates:
        if isinstance(ids, list) and ids and all(type(i) is int and i >= 0 for i in ids):
            if attrs.setdefault("capture.token_ids", ids) != ids:
                attrs["capture.ambiguous_ids"] = True
    if content:
        attrs["capture.logprobs"] = [t.get("logprob") for t in content]
    elif probs.get("token_logprobs"):
        attrs["capture.logprobs"] = probs["token_logprobs"]
    return attrs


def _block_stream(chunks):
    blocks = []
    partial = {}
    for event in chunks:
        kind = event["type"]
        if kind == "content_block_start":
            if event["index"] != len(blocks):
                raise InvalidInputError("Unordered stream blocks")
            blocks.append(event["content_block"].copy())
        elif kind == "content_block_delta":
            i = event["index"]
            delta = event["delta"]
            if "partial_json" in delta:
                partial[i] = partial.get(i, "") + delta["partial_json"]
            else:
                key = {"text_delta": "text", "thinking_delta": "thinking", "signature_delta": "signature"}[
                    delta["type"]
                ]
                blocks[i][key] = blocks[i].get(key, "") + delta[key]
        elif kind == "message_stop":
            for i, raw in partial.items():
                blocks[i]["input"] = json.loads(raw)
            return {"content": blocks}
    raise InvalidInputError("Missing message stop")


def _stream_response(chunks):
    choices = {}
    extra = {}
    for chunk in chunks:
        if chunk.get("type") == "message_start":
            return _block_stream(chunks)
        if chunk.get("prompt_token_ids") is not None:
            extra["prompt_token_ids"] = chunk["prompt_token_ids"]
        if chunk.get("type") == "response.completed":
            return chunk["response"]
        for item in chunk.get("choices", []):
            index = item.get("index", 0)
            choice = choices.setdefault(index, {"message": {"role": "assistant"}})
            msg = choice["message"]
            delta = item.get("delta", {})
            for k in ("content", "reasoning_content", "refusal"):
                if isinstance(delta.get(k), str):
                    msg[k] = msg.get(k, "") + delta[k]
            for call in delta.get("tool_calls") or []:
                calls = msg.setdefault("tool_calls", [])
                pos = call["index"]
                if pos == len(calls):
                    calls.append({"function": {}})
                target = calls[pos]
                for k in ("type", "id"):
                    if call.get(k) is not None:
                        target[k] = call[k]
                for k, v in (call.get("function") or {}).items():
                    if isinstance(v, str):
                        target["function"][k] = target["function"].get(k, "") + v
            if item.get("token_ids"):
                choice.setdefault("token_ids", []).extend(item["token_ids"])
            probs = item.get("logprobs")
            if isinstance(probs, list):
                probs = {"token_logprobs": probs}
            if probs:
                for key in ("content", "token_logprobs", "tokens", "token_ids"):
                    if probs.get(key):
                        choice.setdefault("logprobs", {}).setdefault(key, []).extend(probs[key])
    if not choices:
        raise InvalidInputError("Unrecognized stream events")
    return dict(extra, choices=[choices[i] for i in sorted(choices)])


def _ambiguous_stream(chunks):
    # Deltas with actual output must all carry their IDs if any do. Metadata
    # and terminal chunks need not carry IDs. Never guess a missing boundary.
    prompts = [chunk["prompt_token_ids"] for chunk in chunks if chunk.get("prompt_token_ids") is not None]
    if prompts and any(ids != prompts[0] for ids in prompts):
        return True
    for chunk in chunks:
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if any(delta.get(k) for k in ("content", "reasoning_content", "refusal", "tool_calls")):
                if "capture.token_ids" not in _provider_fields(choice):
                    return True
    return False


def _observe_stream(stream, emit, event):
    iterator = stream._iterator

    def done(error=None):
        latency = max(0, (time.time_ns() - event["time"]) // 1000)
        if error is not None:
            emit("error", data={"type": type(error).__name__}, latency=latency, **event)
        else:
            emit("stream_end", latency=latency, **event)

    def sync():
        try:
            for item in iterator:
                emit("chunk", data=item, **event)
                yield item
        except BaseException as exc:
            done(exc)
            raise
        done()

    async def asynchronous():
        try:
            async for item in iterator:
                emit("chunk", data=item, **event)
                yield item
        except BaseException as exc:
            done(exc)
            raise
        done()

    stream._iterator = asynchronous() if hasattr(iterator, "__aiter__") else sync()


class _Projection:
    def __init__(self):
        self.messages = []
        self.step_count = 0
        self.model = None
        self.requests = {}
        self.chunks = {}
        self.pending = {}
        self.last_prompt = []
        self.finished = False
        self.reward = None
        self.status = RunStatus.RUNNING

    def interrupted(self):
        steps = []
        for key, start in list(self.pending.items()):
            reason = "IncompleteStream" if key in self.chunks else "IncompleteCall"
            if start.get("kind") == "tool_start":
                reason = "IncompleteTool"
            steps.extend(self.steps(dict(start, kind="error", data={"type": reason})))
            self.status = RunStatus.FAILED
        return steps

    def steps(self, event):
        kind = event["kind"]
        if kind == "tool_start":
            self.pending[event["id"]] = event
            return []
        if kind == "chunk":
            self.chunks.setdefault(event["id"], (event, []))[1].append(event["data"])
            return []
        if kind == "finish":
            self.finished = True
            self.reward = event["reward"]
            self.status = RunStatus(event["status"])
            return self.interrupted()
        start = self.pending.get(event["id"])
        if start and start.get("kind") == "tool_start":
            event = dict(start, **event)
        chunks = self.chunks.pop(event["id"], (None, []))[1]
        if kind == "stream_end":
            try:
                event["data"] = _stream_response(chunks)
                kind = event["kind"] = "response"
            except (InvalidInputError, TypeError, KeyError, IndexError, ValueError):
                kind = event["kind"] = "error"
                event["data"] = {"type": "UnrecognizedStream"}
        if kind == "request" and isinstance(event["data"].get("messages"), list):
            n = event.get("reuse", 0)
            if not 0 <= n <= len(self.last_prompt):
                raise IntegrityError("Invalid capture journal prefix")
            self.last_prompt = self.last_prompt[:n] + event["data"]["messages"]
            event["data"]["messages"] = self.last_prompt
        rows = _turns(event)
        attrs = {"capture.kind": kind, "capture.event": event["id"]}
        data = event["data"]
        if kind == "request":
            self.pending[event["id"]] = dict(id=event["id"], time=event["time"])
            self.model = self.model or data.get("model")
            attrs["capture.request"] = {k: v for k, v in data.items() if k != "messages"}
            attrs["capture.request_ns"] = event["time"]
            if "messages" in data:
                attrs["capture.message_count"] = len(data["messages"])
            n = len(self.messages)
            if len(rows) >= n and all(_same_turn(left, right) for left, right in zip(self.messages, rows)):
                changes = {
                    str(i): new for i, (old, new) in enumerate(zip(self.messages, rows)) if not _unchanged(old, new)
                }
                if changes:
                    attrs["capture.input_overrides"] = changes
                attrs["capture.prefix_steps"] = n
                rows = rows[n:]
            else:
                self.messages.clear()
                attrs["capture.context_reset"] = True
            attrs["capture.prompt_end"] = self.step_count + len(rows)
            if not rows:
                self.requests[event["id"]] = attrs
                return []
        else:
            self.pending.pop(event["id"], None)
            attrs.update(self.requests.pop(event["id"], {}))
            attrs["capture.kind"] = kind
            attrs["capture.payload"] = data
            if chunks:
                attrs["capture.chunks"] = chunks
            if kind == "response" and data.get("prompt_token_ids") is not None:
                attrs["capture.prompt_ids"] = data["prompt_token_ids"]
            if "name" in event:
                attrs["capture.tool"] = {k: event[k] for k in ("name", "arguments", "call_id")}
        if not rows:
            rows = [dict(role="environment", content=kind)]
        self.messages.extend(rows)
        self.step_count += len(rows)
        steps = []
        for i, row in enumerate(rows):
            fields = attrs if i == 0 else {"capture.event": event["id"]}
            if kind == "response" and data.get("choices"):
                fields.update(_provider_fields(data["choices"][i]))
                if chunks and "capture.token_ids" in fields and _ambiguous_stream(chunks):
                    fields["capture.ambiguous_ids"] = True
            step = chat.step(
                row,
                attributes=fields,
                timestamp_ns=event["time"],
                latency_us=event.get("latency", 0),
            )
            step.loss_mask = [0] * len(step.tokens)
            steps.append(step)
        return steps


def _lock(stream):
    import fcntl

    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _publish(client, prefix, rid, meta, view, steps):
    fields = dict(status=view.status, total_reward=view.reward)
    if meta is None:
        return client.create_run(
            prefix,
            view.model or "unknown",
            chat.BYTE_SPEC,
            run_id=rid,
            dataset="capture",
            initial_steps=steps,
            **fields,
        )
    return client.append_steps(prefix, rid, steps, chat.BYTE_SPEC, revision=meta.revision, **fields)


def _recover(client, prefix, path):
    try:
        stream = path.open("rb")
    except FileNotFoundError:
        return
    with stream:
        try:
            _lock(stream)
        except BlockingIOError:
            return
        view = _Projection()
        steps = []
        for line in stream:
            if not line.endswith(b"\n"):
                raise IntegrityError("Incomplete capture journal, retained for recovery")
            steps.extend(view.steps(json.loads(line)))
        steps.extend(view.interrupted())
        if steps:
            try:
                prior = client.get_run(prefix, path.stem)
            except NotFoundError:
                prior = None
            if not view.finished:
                view.status = RunStatus.FAILED
            if prior is not None:
                if prior.steps != steps[: len(prior.steps)]:
                    raise IntegrityError("Stored capture disagrees with local journal")
                steps = steps[len(prior.steps) :]
            if prior is None or prior.status == RunStatus.RUNNING:
                _publish(client, prefix, path.stem, prior, view, steps)
            elif steps or (
                view.status != RunStatus.RUNNING and (prior.status != view.status or prior.total_reward != view.reward)
            ):
                raise IntegrityError("Unexpected closed capture")
        path.unlink()


class _Loader:
    def __init__(self, loader, capture):
        self.loader = loader
        self.capture = capture

    def create_module(self, spec):
        return self.loader.create_module(spec)

    def exec_module(self, module):
        self.loader.exec_module(module)
        if not self.capture.closed:
            self.capture.install(module)


class Capture:
    """One agent episode. Network I/O and step construction happen on the uploader thread."""

    def __init__(self, prefix, client, root):
        self.client = client
        self.prefix = prefix
        self.run_id = new_run_id()
        scope = hashlib.sha256(_encode([client.base_url, client.api_key, prefix])).hexdigest()
        self.folder = Path(root) / scope
        self.folder.mkdir(parents=True, mode=0o700, exist_ok=True)
        if self.folder.stat().st_mode & 0o077:
            raise InvalidInputError("Capture directory must be private")
        self.path = self.folder / (self.run_id + ".jsonl")
        self.changed = threading.Condition()
        self.closed = False
        self.error = None
        self.recording_error = None
        self.uploaded = 0
        self.written = 0
        self.last_prompt = []
        self.patches = []
        self.meta = None
        self.owner = os.getpid()
        self.writer = os.fdopen(
            os.open(self.path, os.O_WRONLY | os.O_EXCL | os.O_CREAT | os.O_APPEND, 0o600), "wb", buffering=0
        )
        _lock(self.writer)
        self.thread = threading.Thread(target=self._upload, daemon=True, name="maxq-capture")
        self.thread.start()

    def find_spec(self, fullname, path, target=None):
        if fullname in _TARGETS:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
            if spec and spec.loader:
                spec.loader = _Loader(spec.loader, self)
                return spec
        return None

    def install(self, module):
        name, *methods = _TARGETS[module.__name__]
        for clsname in (name, "Async" + name):
            cls = getattr(module, clsname, None)
            if cls:
                for method in methods:
                    if hasattr(cls, method):
                        self.wrap(cls, method)

    def emit(self, kind, **fields):
        with self.changed:
            if self.closed:
                raise RuntimeError("Capture closed")
            prompt = fields["data"].get("messages") if kind == "request" else None
            if type(prompt) is list:
                n = 0
                for old, new in zip(self.last_prompt, prompt):
                    if not _unchanged(old, new):
                        break
                    n += 1
                if n:
                    fields["reuse"] = n
                    fields["data"] = dict(fields["data"], messages=prompt[n:])
            line = _encode(dict(kind=kind, **fields)) + b"\n"
            if self.writer.write(line) != len(line):
                raise OSError("Incomplete capture journal write")
            if kind == "request":
                suffix = json.loads(line)["data"].get("messages")
                if isinstance(suffix, list):
                    self.last_prompt = self.last_prompt[: fields.get("reuse", 0)] + suffix
            self.written += len(line)
            self.changed.notify_all()

    def observe(self, kind, **fields):
        try:
            self.emit(kind, **fields)
        except Exception as exc:
            if self.recording_error is None:
                self.recording_error = exc
                warnings.warn(f"Capture incomplete ({type(exc).__name__}); inspect finish()", RuntimeWarning)

    def _upload(self):
        try:
            for path in self.folder.glob("*.jsonl"):
                if path != self.path:
                    _recover(self.client, self.prefix, path)
            view = _Projection()
            with self.path.open("rb") as reader:
                while True:
                    with self.changed:
                        self.changed.wait_for(lambda: self.uploaded < self.written)
                        end = self.written
                    steps = []
                    while reader.tell() < end:
                        steps.extend(view.steps(json.loads(reader.readline())))
                    if steps or (self.meta and view.status != RunStatus.RUNNING):
                        self.meta = _publish(self.client, self.prefix, self.run_id, self.meta, view, steps)
                    with self.changed:
                        self.uploaded = end
                        self.changed.notify_all()
                    if view.finished:
                        return
        except Exception as exc:
            with self.changed:
                self.error = exc
                self.changed.notify_all()
            warnings.warn(f"Capture upload stopped ({type(exc).__name__}); journal retained", RuntimeWarning)

    def flush(self):
        with self.changed:
            end = self.written
            self.changed.wait_for(lambda: self.uploaded >= end or self.error is not None)
            if self.error:
                raise self.error
            if self.recording_error:
                raise self.recording_error
            return self.meta

    def defer_reward(self):
        """Drain the journal and leave the run open for a separate scoring process."""
        return self._stop(None, RunStatus.RUNNING)

    def finish(self, reward=None, status=RunStatus.SUCCEEDED):
        if RunStatus(status) == RunStatus.RUNNING:
            raise InvalidInputError("Finish requires a terminal status")
        return self._stop(reward, status)

    def _stop(self, reward, status):
        global _active
        if self.owner != os.getpid():
            return None
        if self.closed:
            return self.flush()
        with self.changed:
            self.emit("finish", reward=reward, status=RunStatus.FAILED if self.recording_error else RunStatus(status))
            self.closed = True
        if _active is self:
            _active = None
        atexit.unregister(self.finish)
        if self in sys.meta_path:
            sys.meta_path.remove(self)
        for cls, name, original, wrapped in reversed(self.patches):
            if getattr(cls, name) is wrapped:
                setattr(cls, name, original)
        try:
            self.thread.join()
            meta = self.flush()
            self.path.unlink()
            return meta
        finally:
            self.writer.close()
            self.client.close()

    def wrap(self, cls, method):
        if any(c is cls and m == method for c, m, _, _ in self.patches):
            return
        original = getattr(cls, method)
        tool = method in ("run", "arun")

        def begin(obj, args, kw):
            event = dict(id=new_run_id(), time=time.time_ns())
            if tool:
                event.update(
                    call_id=kw.get("tool_call_id"),
                    name=getattr(obj, "name", None),
                    arguments=args[0] if args else kw.get("tool_input"),
                )
                self.observe("tool_start", **event)
                # Arguments may be mutated by the tool. Use only the pre-call journal snapshot.
                return dict(id=event["id"], time=event["time"])
            else:
                request = {
                    k: kw[k]
                    for k in (
                        "model",
                        "messages",
                        "input",
                        "system",
                        "instructions",
                        "tools",
                        "previous_response_id",
                        "temperature",
                        "max_tokens",
                        "max_completion_tokens",
                        "max_output_tokens",
                        "parallel_tool_calls",
                        "top_logprobs",
                        "top_k",
                        "frequency_penalty",
                        "presence_penalty",
                        "stop_sequences",
                        "n",
                        "stream_options",
                        "thinking",
                        "reasoning",
                        "top_p",
                        "seed",
                        "tool_choice",
                        "reasoning_effort",
                        "response_format",
                        "stream",
                        "logprobs",
                        "stop",
                    )
                    if k in kw
                }
                self.observe("request", data=request, **event)
            return event

        def complete(event, result):
            if not tool and hasattr(result, "_iterator"):
                _observe_stream(result, self.observe, event)
                return result
            self.observe(
                "tool" if tool else "response",
                data=result,
                latency=max(0, (time.time_ns() - event["time"]) // 1000),
                **event,
            )
            return result

        def failed(event, exc):
            error = {"type": type(exc).__name__}
            if type(getattr(exc, "status_code", None)) is int:
                error["status"] = exc.status_code
            self.observe(
                "error",
                data=error,
                latency=max(0, (time.time_ns() - event["time"]) // 1000),
                **event,
            )

        @functools.wraps(original)
        def sync(obj, *args, **kw):
            if self.owner != os.getpid():
                return original(obj, *args, **kw)
            event = begin(obj, args, kw)
            try:
                result = original(obj, *args, **kw)
            except BaseException as exc:
                failed(event, exc)
                raise
            return complete(event, result)

        @functools.wraps(original)
        async def asynchronous(obj, *args, **kw):
            if self.owner != os.getpid():
                return await original(obj, *args, **kw)
            event = begin(obj, args, kw)
            try:
                result = await original(obj, *args, **kw)
            except BaseException as exc:
                failed(event, exc)
                raise
            return complete(event, result)

        wrapper = asynchronous if inspect.iscoroutinefunction(inspect.unwrap(original)) else sync
        self.patches.append((cls, method, original, wrapper))
        setattr(cls, method, wrapper)


def capture(prefix="agents", *, spool=None, model_client=None):
    """Start recording one episode. Call finish(reward) to close before process exit."""
    global _active
    if _active is not None:
        raise RuntimeError("Finish the current capture first")
    client = MaxQClient(os.environ["MAXQ_URL"], os.environ["MAXQ_API_KEY"])
    session = Capture(prefix, client, spool or Path.home() / ".maxq" / "capture")
    _active = session
    atexit.register(session.finish)
    sys.meta_path.insert(0, session)
    for module in _TARGETS:
        if module in sys.modules:
            session.install(sys.modules[module])
    if model_client:
        session.wrap(model_client, "create")
    return session
