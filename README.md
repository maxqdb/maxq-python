# MaxQ for Python

Store, search and replay agent trajectories. Python 3.10 or later. No runtime dependencies.

## First query

From this checkout, install into your virtual environment.

```sh
python -m pip install .
```

Set `MAXQ_URL=https://api.maxquery.dev` and `MAXQ_NAMESPACE` to your corpus name. Load `MAXQ_API_KEY` from your secret manager using a scoped read key from [Keys](https://app.maxquery.dev/keys).

Save as `runs.py` and run `python runs.py`.

```python
import os
from maxq import MaxQClient, chat

corpus = os.environ["MAXQ_NAMESPACE"]
url = os.environ["MAXQ_URL"]
key = os.environ["MAXQ_API_KEY"]

with MaxQClient(url, api_key=key) as db:
    failed = db.search(corpus, status="Failed", top_k=5)
    print([run.run_id for run in failed])
```

An empty list means no matching runs. Append the next examples to the same file to try a full round trip in a scratch corpus with write access.

## Record a conversation

```python
messages = [
    {"role": "user", "content": "What is 17 × 3?"},
    {"role": "assistant", "content": "51"},
]

with MaxQClient(url, api_key=key) as db:
    saved = chat.ingest(db, corpus, messages, tags={"task": "arithmetic"})
    run = db.get_run(corpus, saved.run_id)
    assert chat.messages(run) == messages
    print(run.run_id)
```

For text, `chat.ingest` stores the original messages and uses UTF-8 bytes for replay. To preserve model tokens for training, include `token_ids` on every message and pass the matching `TokenizerSpec` as `tokenizer`.

## Replay, fork and export

```python
with MaxQClient(url, api_key=key) as db:
    assert db.replay(corpus, run.run_id) == run.tokens
    child = db.fork_run(corpus, run.run_id, at_step=0)
    print(child.run_id)
    batch = db.export_training_batch(corpus, [run.run_id], raw=True)
    with open("batch.mqtr", "xb") as output:
        output.write(batch)
```

The fork includes the first step. Export writes the original run to `batch.mqtr` and refuses to overwrite an existing file.

## Errors

Catch `maxq.MaxQError` and inspect `code` and `status_code`. For a 401, check the key. For a 403, check its corpus and permissions. Keep credentials and run contents out of logs.

## Optional dependencies

Install `.[numpy]` or `.[torch]` for array or tensor adapters. The `.[fast]` extra accelerates BLAKE3 integrity checks.

## Test

Run `python3 -S -m unittest discover -s tests` from the repository root. The tests use loopback HTTP and need no account.
