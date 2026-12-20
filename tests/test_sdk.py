"""Exercise the Python distribution over an actual loopback socket."""

import json
import os
import struct
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import maxq
from maxq import MaxQClient, chat


class RecordHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply(self, status, data):
        raw = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        path = urlsplit(self.path)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.headers.get("Authorization") != "Bearer test":
            return self.reply(401, {"message": "authentication required"})
        prefix = body.get("prefix") or parse_qs(path.query).get("prefix", [None])[0]
        if prefix == "unavailable":
            return self.reply(503, {"message": "service unavailable"})
        if prefix == "paced":
            return self.reply(429, {"retry_after_ms": 500})
        if path.path == "/v1/s3/record/search":
            if body["prefix"] != "example" or body.get("status") not in ("Failed", "Succeeded"):
                return self.reply(400, {"message": "invalid search"})
            if body["status"] == "Failed":
                return self.reply(200, {"hits": []})
            return self.reply(200, {"hits": [self.meta]})
        if path.path == "/v1/s3/record/fork":
            if prefix != "example" or body["parent_run_id"] != self.meta["run_id"]:
                return self.reply(404, {})
            return self.reply(
                200,
                {
                    **self.meta,
                    "run_id": body["run_id"],
                    "parent_run_id": body["parent_run_id"],
                    "fork_step_idx": body["at_step"],
                },
            )
        if path.path == "/v1/s3/record/training":
            if body["query"]["prefix"] != "example" or body["run_ids"] != [self.meta["run_id"]]:
                return self.reply(404, {})
            tokens = [t for step in self.record["steps"] for t in step["tokens"]]
            n = len(tokens)
            batch = maxq.TrainingBatch(
                tokenizer=maxq.TokenizerSpec.from_wire_dict(self.meta["tokenizer"]),
                batch_size=1,
                run_ids=body["run_ids"],
                input_ids=tokens,
                cu_seqlens=[0, n],
                loss_mask=[1] * n,
                logprobs=[0.0] * n,
                has_logprobs=[0] * n,
                rewards=[0.0],
                advantages=[0.0],
            )
            frame = batch.encode_mqtr()
            self.send_response(200)
            self.send_header("Content-Length", str(len(frame)))
            self.send_header("Content-Type", "application/octet-stream")
            self.end_headers()
            self.wfile.write(frame)
            return
        if path.path != "/v1/s3/record" or parse_qs(path.query) != {"prefix": ["example"]}:
            return self.reply(404, {})
        steps = body["steps"]
        self.meta = {
            **body["create"],
            "run_id": body["run_id"],
            "tokenizer": body["tokenizer"],
            "status": body["status"],
            "total_reward": body["total_reward"],
            "step_count": len(steps),
            "total_tokens": sum(len(s["tokens"]) for s in steps),
            "revision": 1,
            "created_at_ns": 1,
            "updated_at_ns": 1,
        }
        self.record = {"run": self.meta, "steps": steps, "embedding": None, "atif": body["atif"]}
        self.reply(200, self.meta)

    def do_GET(self):
        path = urlsplit(self.path)
        query = parse_qs(path.query)
        if path.path == "/v1/s3/export":
            body = struct.pack("<4sIQQIII", b"MQEX", 2, 1, 2, 65, 66, 67)
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-MaxQ-Format", "mqex-v1-stream")
            self.send_header("X-MaxQ-Expected-Runs", "2")
            self.send_header("X-MaxQ-Expected-Tokens", "3" if query["prefix"] == ["example"] else "4")
            self.end_headers()
            self.wfile.write(body)
            return
        start = query.pop("start", None)
        end = query.pop("end", None)
        if path.path != "/v1/s3/record" or query != {"prefix": ["example"], "run_id": [self.meta["run_id"]]}:
            return self.reply(404, {})
        if start is not None:
            tokens = [t for step in self.record["steps"] for t in step["tokens"]]
            return self.reply(200, {"tokens": tokens[int(start[0]) : int(end[0]) if end else None]})
        self.reply(200, self.record)


class SDKTests(unittest.TestCase):
    def setUp(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), RecordHandler)
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}"

    def test_chat_round_trip_and_connection_reuse(self):
        rows = [{"role": "user", "content": "17 × 3?"}, {"role": "assistant", "content": "51"}]
        source = json.dumps(rows, ensure_ascii=False, indent=2).encode()
        with MaxQClient(self.url, api_key="test") as db:
            saved = chat.ingest(db, "example", source, tags={"task": "arithmetic"})
            run = db.get_run("example", saved.run_id)
        self.assertEqual(run.tags, {"task": "arithmetic"})
        self.assertEqual(chat.messages(run), rows)
        self.assertEqual(chat.export_json(run), source)
        self.assertEqual(len(run.tokens), saved.total_tokens)

    def test_corpus_workflow(self):
        messages = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi"}]
        with patch.dict(os.environ, MAXQ_URL=self.url, MAXQ_API_KEY="test"), maxq.MaxQ() as db:
            corpus = db.corpus("example")
            self.assertEqual(corpus.search(status="failed"), [])
            saved = corpus.ingest(messages)
            (hit,) = corpus.search(status=maxq.RunStatus.SUCCEEDED)
            self.assertEqual(hit.id, saved.run_id)
            run = corpus.run(hit.id)
            record = run.get()
            self.assertEqual(run.replay(), record.tokens)
            self.assertEqual(run.replay(start_token=1, end_token=5), record.tokens[1:5])
            fork = run.fork(step=0)
            self.assertEqual((fork.parent_run_id, fork.fork_step_idx), (run.id, 0))
            self.assertNotEqual(fork.id, saved.id)
            batch = run.export()
            self.assertEqual(list(batch.input_ids), record.tokens)
            self.assertEqual(maxq.decode_mqtr(batch.encode_mqtr()), batch)

    def test_explicit_settings_and_invalid_arguments(self):
        with patch.dict(os.environ, MAXQ_URL="invalid", MAXQ_API_KEY=""):
            with self.assertRaises(maxq.InvalidInputError):
                maxq.MaxQ()
            with maxq.MaxQ(self.url, "test") as db:
                corpus = db.corpus("example")
                self.assertEqual(corpus.search(status="FAILED"), [])
                with self.assertRaises(maxq.InvalidInputError):
                    corpus.search(status="unknown")
                with self.assertRaises(maxq.InvalidInputError):
                    corpus.run(maxq.new_run_id()).fork(step=-1)
                with self.assertRaises(maxq.InvalidInputError):
                    corpus.export([])

    def test_retry_guidance_tracks_request_semantics(self):
        messages = [{"role": "user", "content": "hello"}]
        with maxq.MaxQ(self.url, "test", max_retries=0) as db:
            corpus = db.corpus("unavailable")
            with self.assertRaises(maxq.MaxQError) as read:
                corpus.search(status="failed")
            self.assertTrue(read.exception.retryable)
            with self.assertRaises(maxq.MaxQError) as write:
                corpus.ingest(messages)
            self.assertEqual(write.exception.status_code, 503)
            self.assertFalse(write.exception.retryable)
            self.assertIn("write", write.exception.hint)
            with self.assertRaises(maxq.RateLimitedError) as paced:
                db.corpus("paced").ingest(messages)
            self.assertTrue(paced.exception.retryable)
            self.assertEqual(paced.exception.retry_after_ms, 500)
            paced.exception.details["batches_committed"] = 1
            self.assertFalse(paced.exception.retryable)

    def test_authentication_error(self):
        with MaxQClient(self.url) as db, self.assertRaises(maxq.AuthError):
            chat.ingest(db, "example", [{"role": "user", "content": "hello"}])

    def test_export_checks_final_totals(self):
        with MaxQClient(self.url) as db:
            self.assertEqual(list(db.s3_export_runs("example")), [struct.pack("<I", 65), struct.pack("<II", 66, 67)])
            with self.assertRaises(maxq.CorruptionError):
                list(db.s3_export_runs("mismatch"))

    def test_training_round_trip_and_integrity(self):
        batch = maxq.TrainingBatch(
            tokenizer=maxq.TokenizerSpec.standard("bytes", 256),
            batch_size=1,
            run_ids=[maxq.new_run_id()],
            input_ids=list(b"AB"),
            cu_seqlens=[0, 2],
            loss_mask=[0, 1],
            logprobs=[0.0, 0.0],
            has_logprobs=[0, 0],
            rewards=[1.0],
            advantages=[0.0],
        )
        frame = bytearray(maxq.encode_mqtr(batch))
        self.assertEqual(maxq.decode_mqtr(frame), batch)
        frame[-1] ^= 1
        with self.assertRaises(maxq.IntegrityError):
            maxq.decode_mqtr(frame)

    def test_public_imports(self):
        for name in maxq.__all__:
            with self.subTest(name=name):
                self.assertIsNotNone(getattr(maxq, name))

    def test_dlpack_does_not_mutate_global_pythonapi(self):
        import array
        import ctypes

        self.assertIsNone(ctypes.pythonapi.PyCapsule_New.argtypes)
        buf = maxq.ZeroCopyBuffer(array.array("i", [1, 2, 3, 4]), "i32")
        capsule = buf.__dlpack__()
        self.assertEqual(type(capsule).__name__, "PyCapsule")
