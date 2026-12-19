"""Record chat messages without inferring a model tokenizer or discarding tool payloads."""

from __future__ import annotations

import json

from ._records import RunStatus
from .errors import InvalidInputError, _chk
from .session import new_run_id
from .types import StepInput, StepRole, TokenizerSpec, ToolCallSpan

BYTE_SPEC = TokenizerSpec.standard("chat-json-utf8-v1", 256)
_MESSAGE = "maxq.chat.message"
_PARTIAL = "maxq.chat.partial"


def _json(value):
    try:
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise InvalidInputError("Use JSON messages with finite numbers and string keys") from exc


def step(message, *, token_ids=None, attributes=None, **fields):
    """One message per step. Without logged IDs, use BYTE_SPEC for the whole session."""
    _chk(isinstance(message, dict) and isinstance(message.get("role"), str), "Provide a message object with a role")
    role = StepRole.from_wire(message["role"])
    raw = _json(message)
    if token_ids is None:
        _chk(fields.get("logprobs") is None, "Supply matching token_ids with logprobs or omit both")
        token_ids = raw.encode("utf-8")
    try:
        ids = list(token_ids)
    except TypeError as exc:
        raise InvalidInputError("Provide token_ids as an array of unsigned integers") from exc
    _chk(ids and all(type(i) is int and 0 <= i < 2**32 for i in ids), "Provide nonempty unsigned 32-bit token_ids")
    spans = []
    calls = message.get("tool_calls") or []
    _chk(isinstance(calls, list), "Provide tool_calls as an array of function calls")
    for call in calls:
        _chk(isinstance(call, dict), "Provide an object for each tool call")
        function = call.get("function", call)
        name = function.get("name") if isinstance(function, dict) else None
        _chk(isinstance(name, str) and name, "Provide tool_calls[].function.name and arguments")
        spans.append(ToolCallSpan(name, 0, len(ids), call.get("id")))
    _chk(attributes is None or isinstance(attributes, dict), "Provide attributes as a JSON object")
    attrs = dict(attributes or {})
    _chk(_MESSAGE not in attrs and _PARTIAL not in attrs, "Rename the reserved chat attribute")
    attrs[_MESSAGE] = raw
    return StepInput(role, ids, attributes=attrs, tool_calls=spans, **fields)


def messages(run, *, before=None):
    """Logged messages before a zero-based step. A partial step returns only a truncation marker."""
    if before is not None:
        _chk(type(before) is int and 0 <= before <= len(run.steps), "Choose a step from 0 through run.step_count")
    try:
        return [
            {"maxq_partial": True, "content": None}
            if s.attributes.get(_PARTIAL)
            else json.loads(s.attributes[_MESSAGE])
            for s in run.steps[:before]
        ]
    except (KeyError, TypeError, ValueError) as exc:
        raise InvalidInputError("Not a chat recording. Inspect run.steps or use rebuild_model_input for ATIF") from exc


def _document(raw, rows, model, run_id, reward, tools):
    """ATIF view plus original source. Never identify re-encoded tokens as logged inference IDs."""
    steps = []
    for msg in rows:
        role = msg["role"]
        if role == "tool" and steps:
            result = {"source_call_id": msg.get("tool_call_id"), "content": msg.get("content")}
            steps[-1].setdefault("observation", {"results": []})["results"].append(result)
            continue
        source = {"system": "system", "assistant": "agent"}.get(role, "user")
        st = dict(step_id=len(steps) + 1, source=source, message=msg.get("content") or "")
        if msg.get("reasoning_content") is not None:
            st["reasoning_content"] = msg["reasoning_content"]
        for call in msg.get("tool_calls") or []:
            func = call.get("function", call)
            if call.get("id"):
                st.setdefault("tool_calls", []).append(
                    dict(tool_call_id=call["id"], function_name=func["name"], arguments=func.get("arguments"))
                )
        steps.append(st)
    agent = dict(name="chat", version="1", model_name=model)
    if tools is not None:
        agent["tool_definitions"] = tools
    return _json(
        dict(
            schema_version="ATIF-v1.8",
            session_id=run_id,
            agent=agent,
            steps=steps,
            extra={"maxq_chat_json": raw, "reward": reward},
        )
    )


def ingest(
    client, prefix, source, *, tokenizer=None, encode=None, model_id=None, dataset="chat", tags=None, reward=None
):
    """Load a UTF-8 message array or {messages: [...]} object, preserving the source verbatim.

    For logged IDs supply their TokenizerSpec. For text use the byte default or provide
    a matching TokenizerSpec and encode(message) returning the desired token IDs.
    """
    try:
        raw = source.decode("utf-8") if isinstance(source, bytes) else source
        if not isinstance(raw, str):
            raw = _json(raw)
        data = json.loads(raw)
    except ValueError as exc:
        raise InvalidInputError("Provide UTF-8 JSON with a messages array") from exc
    doc = data if isinstance(data, dict) else {"messages": data}
    rows = doc.get("messages")
    _chk(isinstance(rows, list) and rows, "Provide a nonempty messages array")
    _chk(isinstance(doc.get("tags", {}), dict), "Provide tags as a JSON object")
    _chk(encode is None or (callable(encode) and tokenizer is not None), "Pass tokenizer and encode together")
    model = model_id or doc.get("model") or "unspecified"
    run_id = new_run_id()
    total = doc.get("reward") if reward is None else reward
    steps = []
    for i, msg in enumerate(rows):
        _chk(isinstance(msg, dict), f"Provide an object at messages[{i}]")
        ids = msg.get("token_ids")
        logged = ids is not None
        if not logged and encode is not None:
            ids = encode(msg)
        _chk((ids is None) == (tokenizer is None), "Pass tokenizer=TokenizerSpec for IDs and encode for missing IDs")
        _chk(logged or msg.get("logprobs") is None, "Supply logged token_ids with logprobs")
        steps.append(
            step(
                msg,
                token_ids=ids,
                logprobs=msg.get("logprobs"),
                timestamp_ns=msg.get("timestamp_ns", 0),
                reward=msg.get("reward"),
                attributes=msg.get("attributes"),
                latency_us=msg.get("latency_us", 0),
                loss_mask=msg.get("loss_mask"),
            )
        )
    return client.create_run(
        prefix,
        model,
        tokenizer or BYTE_SPEC,
        run_id=run_id,
        dataset=dataset,
        tags={**doc.get("tags", {}), **(tags or {})},
        initial_steps=steps,
        status=RunStatus.SUCCEEDED,
        total_reward=total,
        atif=_document(raw, rows, model, run_id, total, doc.get("tools")),
    )


def export_json(run):
    """Original UTF-8 chat file; for a streaming recording, serialize the ordered messages."""
    if run.atif:
        original = (json.loads(run.atif).get("extra") or {}).get("maxq_chat_json")
        if original is not None:
            return original.encode("utf-8")
    return _json(messages(run)).encode("utf-8")


def inference_samples(run):
    """Extract logged prompt/answer ID pairs. Refuse incomplete traces rather than infer boundaries."""
    rows = []
    for step in run.steps:
        attrs = step.attributes
        event = attrs.get("capture.kind")
        _chk(event != "error", "Cannot align a failed call")
        if event != "response":
            continue
        choices = attrs["capture.payload"].get("choices") or []
        _chk(len(choices) == 1, "Expected one recorded choice per call")
        _chk(not attrs.get("capture.ambiguous_ids"), "Conflicting or partial provider token IDs")
        prompt = attrs.get("capture.prompt_ids")
        answer = attrs.get("capture.token_ids")
        for ids in (prompt, answer):
            _chk(
                isinstance(ids, list) and ids and all(type(i) is int and 0 <= i < 2**32 for i in ids),
                "The provider must report both prompt and response token IDs",
            )
        row = dict(prompt_ids=prompt, response_ids=answer, reward=run.total_reward)
        if "capture.logprobs" in attrs:
            probabilities = attrs["capture.logprobs"]
            _chk(
                len(probabilities) == len(answer) and all(type(p) in (int, float) for p in probabilities),
                "Missing or misaligned provider logprobs",
            )
            row["logprobs"] = probabilities
        rows.append(row)
    _chk(rows, "No recorded inference samples")
    return rows


def score(client, prefix, run_id, reward, *, status=RunStatus.SUCCEEDED):
    """Close an episode handed off by defer_reward(), without overwriting a prior outcome."""
    status = RunStatus(status)
    _chk(status != RunStatus.RUNNING and type(reward) in (int, float), "Provide a terminal status and numeric reward")
    run = client.get_run(prefix, run_id)
    _chk(run.dataset == "capture" and run.tokenizer == BYTE_SPEC, "Expected a capture run")
    if run.status != RunStatus.RUNNING:
        _chk(run.status == status and run.total_reward == reward, "Episode already has a different outcome")
        return run
    return client.append_steps(
        prefix, run_id, [], run.tokenizer, revision=run.revision, status=status, total_reward=reward
    )


def requests(run):
    """Yield captured request parameters, restoring each prompt including exact overrides."""
    timeline = messages(run)
    calls = [s.attributes for s in run.steps if "capture.request" in s.attributes]
    for attrs in sorted(calls, key=lambda a: a.get("capture.request_ns", 0)):
        _chk("capture.prompt_end" in attrs, "Capture predates explicit prompt boundaries")
        data = dict(attrs["capture.request"])
        if "capture.message_count" in attrs:
            end = attrs["capture.prompt_end"]
            count = attrs["capture.message_count"]
            _chk(0 <= count <= end <= len(timeline), "Invalid captured prompt boundary")
            prompt = timeline[end - count : end]
            head = int(data.get("system", data.get("instructions")) is not None)
            for i, value in attrs.get("capture.input_overrides", {}).items():
                pos = int(i) - head
                if pos >= 0:
                    _chk(pos < count, "Invalid captured message override")
                    prompt[pos] = value
            data["messages"] = prompt
        yield data
