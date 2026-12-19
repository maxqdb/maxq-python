"""OpenTelemetry GenAI spans to context-graph (`.mtcg`) sessions, and the OTel span exporter."""

from __future__ import annotations
import hashlib
import json
import operator
import uuid
from typing import Any, Mapping, Sequence
from .client import MaxQClient
from .types import format_run_id

_ROLE_U8 = {
    "system": 0,
    "developer": 1,
    "user": 2,
    "human": 2,
    "assistant": 3,
    "model": 3,
    "agent": 3,
    "thinking": 4,
    "reasoning": 4,
    "tool_call": 5,
    "tool": 6,
    "tool_result": 6,
    "environment": 7,
}


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    return obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default)


def _otlp_val(v: Any) -> Any:
    if not isinstance(v, Mapping):
        return v
    for k, fn in (("stringValue", str), ("intValue", int), ("doubleValue", float), ("boolValue", bool)):
        if k in v:
            return fn(v[k])
    return [_otlp_val(x) for x in v["arrayValue"].get("values", ())] if "arrayValue" in v else v


def _otlp_attrs(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    return {str(e["key"]): _otlp_val(e.get("value")) for e in (raw or ()) if isinstance(e, Mapping) and "key" in e}


def _stable_rid(key: Any) -> str:
    try:
        if isinstance(key, int) and not isinstance(key, bool) and 0 <= key < (1 << 128):
            return format_run_id(key)
        return str(uuid.UUID(str(key).strip()))
    except ValueError:
        return str(uuid.UUID(bytes=hashlib.blake2b(str(key).encode("utf-8"), digest_size=16).digest()))


def _parse_msgs(raw: Any, def_r: int) -> list[tuple[int, str, bool, str]]:
    if raw is None:
        return []
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except Exception:
        return [(def_r, "", False, raw)]
    out: list[tuple[int, str, bool, str]] = []
    for m in [parsed] if isinstance(parsed, Mapping) else (parsed if isinstance(parsed, list) else []):
        if isinstance(m, str):
            out.append((def_r, "", False, m))
        elif isinstance(m, Mapping):
            c = m.get("content") if m.get("content") is not None else m.get("parts")
            txt = (
                c
                if isinstance(c, str)
                else ("" if c is None else json.dumps(c, ensure_ascii=False, separators=(",", ":")))
            )
            out.append(
                (
                    _ROLE_U8.get(str(m.get("role") or "").lower(), def_r),
                    str(m.get("tool_name") or m.get("name") or ""),
                    bool(m.get("is_error", False)),
                    txt,
                )
            )
    return out


def _collect_spans(data: Any) -> list[tuple[dict[str, Any], Any]]:
    if isinstance(data, Mapping) and "resourceSpans" in data:
        return [
            (_otlp_attrs((rs.get("resource") or {}).get("attributes")), sp)
            for rs in (data.get("resourceSpans") or ())
            for ss in (rs.get("scopeSpans") or ())
            for sp in (ss.get("spans") or ())
        ]
    if isinstance(data, Mapping):
        return [({}, data)]
    return [({}, s) for s in data] if (isinstance(data, Sequence) and not isinstance(data, (bytes, bytearray))) else []


def otel_to_tcg_sessions(otlp_data: Any) -> list[dict[str, Any]]:
    data = json.loads(otlp_data) if isinstance(otlp_data, str) else otlp_data
    by_sess: dict[str, list[tuple[int, str, bool, dict[str, Any], list[Any]]]] = {}
    for res_a, sp in _collect_spans(data):
        attrs = {**res_a, **_otlp_attrs(_get(sp, "attributes"))}
        ctx = _get(sp, "context")
        tid = _get(ctx, "trace_id") if ctx is not None else _get(sp, "traceId", _get(sp, "trace_id", ""))
        sid = str(_get(ctx, "span_id") if ctx is not None else _get(sp, "spanId", _get(sp, "span_id", "")))
        st_raw = int(_get(sp, "start_time", _get(sp, "startTimeUnixNano", 0)) or 0)
        ts_ms = st_raw // 1_000_000 if st_raw > 10**14 else st_raw
        st_obj = _get(sp, "status")
        sc = str(_get(st_obj, "status_code", _get(st_obj, "code", 0))).upper()
        is_err = sc in ("ERROR", "STATUSCODE.ERROR", "2") or bool(attrs.get("error.type"))
        skey = str(attrs.get("gen_ai.conversation.id") or attrs.get("session.id") or tid or sid or "default")
        by_sess.setdefault(skey, []).append((ts_ms, sid, is_err, attrs, list(_get(sp, "events") or ())))
    sessions: list[dict[str, Any]] = []
    for skey, spans in by_sess.items():
        spans.sort(key=operator.itemgetter(0, 1))
        items = []
        dedup = {}
        calls = []
        tags = set()
        parent_rid = None
        eval_passed = None
        reward = None
        any_err = False

        def intern(role: int, tool: str, err: bool, text: str, ts: int) -> int:
            key = (role, tool, err, text)
            if key not in dedup:
                dedup[key] = len(items)
                items.append({"role": role, "tool_name": tool, "is_error": err, "ts_ms": ts, "text": text})
            return dedup[key]

        for ts_ms, _, err, attrs, events in spans:
            any_err = any_err or err
            tags.update(str(attrs[tk]) for tk in ("gen_ai.request.model", "gen_ai.system") if attrs.get(tk))
            pkey = attrs.get("gen_ai.parent_conversation.id") or attrs.get("maxq.parent_session_id")
            if pkey and not parent_rid:
                parent_rid = _stable_rid(pkey)
            if attrs.get("maxq.eval_passed") is not None:
                eval_passed = bool(attrs["maxq.eval_passed"])
            rw = attrs.get("maxq.reward")
            rw = attrs.get("gen_ai.evaluation.score.value") if rw is None else rw
            if rw is not None:
                reward = float(rw)
            ri = attrs.get("gen_ai.input.messages")
            ro = attrs.get("gen_ai.output.messages")
            in_m = _parse_msgs(attrs.get("gen_ai.system_instructions"), 0) + _parse_msgs(
                attrs.get("gen_ai.prompt") if ri is None else ri, 2
            )
            out_m = _parse_msgs(attrs.get("gen_ai.completion") if ro is None else ro, 3)
            for pfx, dest, def_r in (("gen_ai.prompt.", in_m, 2), ("gen_ai.completion.", out_m, 3)):
                idxs = {int(k.split(".")[2]) for k in attrs if k.startswith(pfx) and k.split(".")[2].isdigit()}
                for idx in sorted(idxs):
                    mr = _ROLE_U8.get(str(attrs.get(f"{pfx}{idx}.role") or "").lower(), def_r)
                    dest.append((mr, "", False, str(attrs.get(f"{pfx}{idx}.content") or "")))
            tname = str(attrs.get("gen_ai.tool.name") or "")
            if tname:
                ta = attrs.get("gen_ai.tool.call.arguments")
                if ta is not None:
                    in_m.append((5, tname, False, ta if isinstance(ta, str) else json.dumps(ta)))
                tr = attrs.get("gen_ai.tool.call.result")
                if tr is not None:
                    out_m.append((6, tname, err, tr if isinstance(tr, str) else json.dumps(tr)))
            for ev in events:
                en = str(_get(ev, "name") or "")
                ea = _otlp_attrs(_get(ev, "attributes"))
                if en in ("gen_ai.system.message", "gen_ai.user.message", "gen_ai.tool.message"):
                    in_m.append(
                        (_ROLE_U8.get(en.split(".")[1], 2), str(ea.get("id") or ""), err, str(ea.get("content") or ""))
                    )
                elif en in ("gen_ai.assistant.message", "gen_ai.choice"):
                    out_m.append((3, "", err, str(ea.get("content") or _get(ea.get("message"), "content", ""))))
            if in_m or out_m:
                calls.append(
                    {
                        "call_idx": len(calls),
                        "ts_ms": ts_ms,
                        "input_items": [intern(*m, ts_ms) for m in in_m],
                        "output_items": [intern(*m, ts_ms) for m in out_m],
                    }
                )
        if calls:
            sessions.append(
                {
                    "run_id": _stable_rid(skey),
                    "parent_run_id": parent_rid,
                    "parent_call_idx": None,
                    "eval_tags": sorted(tags),
                    "eval_passed": (not any_err) if eval_passed is None else eval_passed,
                    "reward": reward,
                    "items": items,
                    "calls": calls,
                }
            )
    return sessions


class OtelSpanExporter:
    def __init__(self, client: MaxQClient, prefix: str, *, compression_level: int = 3) -> None:
        self.client = client
        self.prefix = prefix
        self.compression_level = int(compression_level)
        self._shutdown = False

    def export(self, spans: Sequence[Any]) -> int:
        if self._shutdown:
            return 1
        try:
            sessions = otel_to_tcg_sessions(spans)
            if sessions:
                self.client.tcg_ingest(self.prefix, sessions, compression_level=self.compression_level)
            return 0
        except Exception:
            return 1

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        del timeout_millis
        return not self._shutdown

    def shutdown(self) -> None:
        self._shutdown = True
