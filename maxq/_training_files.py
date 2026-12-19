"""Portable, self-checking step snapshot and trainer interchange files."""

from __future__ import annotations

import hashlib
import json
import mmap
from pathlib import Path
import tempfile

from .errors import CorruptionError, _chk
from .training import Snapshot, Epoch, _canonical
from ._samples import Samples


_RAW = "snapshot.mqsi"
_ROWS = "train.jsonl"
_MANIFEST = "manifest.json"


def _sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _name(name):
    _chk(
        isinstance(name, str) and name.startswith("train.") and Path(name).name == name and "\\" not in name,
        "expected a train.* file name",
    )
    return name


def _records(snapshot, layout, decode):
    _chk(layout != "torch", "choose a serializable row layout")
    rows = Samples(Epoch(snapshot, range(len(snapshot)), "", None), layout, decode)
    for step, row in zip(snapshot, rows):
        result = {k: v.tolist() if isinstance(v, memoryview) else v for k, v in row.items()}
        yield dict(run_id=step.run_id, step=step.index, revision=step.revision, **result)


def _columnar(root, columnar):
    # Accept the installed table module rather than importing optional readers at SDK startup.
    name, pa, codec = columnar
    _chk(_name(name) != _ROWS, "duplicate trainer file")
    path = root / name
    with (root / _ROWS).open("rb") as src:
        rows = [json.loads(line) for line in src]
    _chk(rows, "a columnar export needs at least one step")
    table = pa.Table.from_pylist(rows)
    if codec is None:
        with pa.ipc.new_stream(str(path), table.schema) as writer:
            writer.write_table(table)
        with pa.ipc.open_stream(str(path)) as reader:
            check = reader.read_all()
    else:
        codec.write_table(table, path)
        check = codec.read_table(path)
    _chk(check.equals(table), "columnar round trip mismatch", CorruptionError)
    return name


def write(snapshot, path, layout, decode, columnar):
    dest = Path(path)
    _chk(not dest.exists(), "dataset directory already exists")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp)
        (root / _RAW).write_bytes(snapshot._raw)
        files = {_RAW: hashlib.sha256(snapshot._raw).hexdigest()}
        digest = hashlib.sha256()
        with (root / _ROWS).open("wb") as out:
            for row in _records(snapshot, layout, decode):
                line = _canonical(row) + b"\n"
                digest.update(line)
                out.write(line)
        files[_ROWS] = digest.hexdigest()
        if columnar is not None:
            name = _columnar(root, columnar)
            files[name] = _sha(root / name)
        manifest = dict(
            version=1,
            snapshot=snapshot.snapshot_id,
            selection=snapshot.selection,
            tokenizer=snapshot.batch.tokenizer.to_wire_dict(),
            layout=layout,
            steps=len(snapshot),
            sha256=files,
        )
        (root / _MANIFEST).write_bytes(_canonical(manifest) + b"\n")
        load(root, snapshot.snapshot_id)
        root.rename(dest)
        return manifest


def load(path, expected_id):
    root = Path(path)
    info = json.loads((root / _MANIFEST).read_bytes())
    files = info["sha256"]
    _chk(info["version"] == 1 and {_RAW, _ROWS} <= files.keys(), "invalid training manifest", CorruptionError)
    for name, checksum in files.items():
        if name != _RAW:
            _name(name)
        _chk(_sha(root / name) == checksum, f"dataset checksum mismatch: {name}", CorruptionError)
    with (root / _RAW).open("rb") as f:
        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
    result = Snapshot(data, info["selection"])
    _chk(
        result.snapshot_id == info["snapshot"]
        and len(result) == info["steps"]
        and result.batch.tokenizer.to_wire_dict() == info["tokenizer"],
        "manifest disagrees with batch",
        CorruptionError,
    )
    _chk(expected_id is None or expected_id == result.snapshot_id, "unexpected snapshot", CorruptionError)
    return result
