"""Exercise the Python distribution over an actual loopback socket."""

import json
import struct
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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
        if path.path != "/v1/s3/record" or query != {"prefix": ["example"], "run_id": [self.meta["run_id"]]}:
            return self.reply(404, {})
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
