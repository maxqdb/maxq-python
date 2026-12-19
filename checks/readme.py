"""Run the wheel's README examples in separate processes against a loopback fixture."""
import re
import subprocess
import sys
import threading
from http.server import ThreadingHTTPServer
from importlib.metadata import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import maxq


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_sdk import RecordHandler


class Handler(RecordHandler):
    def do_POST(self):
        if urlsplit(self.path).path.endswith("/fork"):
            self.server.forked = True
        super().do_POST()


examples = re.findall(r"^```python\n(.*?)^```", metadata("maxq").get_payload(), re.M | re.S)
assert len(examples) == 2
with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server, TemporaryDirectory() as directory:
    env = dict(MAXQ_API_KEY="test", MAXQ_NAMESPACE="example", MAXQ_URL=f"http://127.0.0.1:{server.server_port}")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        for example in examples:
            subprocess.run([sys.executable, "-I", "-c", example], cwd=directory, env=env, check=True, timeout=15)
        assert server.forked
        output, = Path(directory).glob("*.mqtr")
        assert maxq.decode_mqtr(output.read_bytes()).batch_size == 1
    finally:
        server.shutdown()
