# MaxQ for Python

Record agent trajectories, replay the exact tokens, and export training batches.

Python 3.10+ · standard library only

## Install

Install from the repository root with your virtual environment active.

```sh
python -m pip install .
```

## Find failed runs

Create a read key in [Keys](https://app.maxquery.dev/keys). Replace `my-corpus` with its corpus. In Bash or Zsh, paste the key when the terminal waits for input, then press Enter.

```sh
export MAXQ_URL=https://api.maxquery.dev
export MAXQ_NAMESPACE=my-corpus
export MAXQ_API_KEY
read -rs MAXQ_API_KEY
```

Save as `runs.py` and run `python runs.py`.

```python
import os
from maxq import MaxQClient

corpus = os.environ["MAXQ_NAMESPACE"]
with MaxQClient(os.environ["MAXQ_URL"], api_key=os.environ["MAXQ_API_KEY"]) as db:
    runs = db.search(corpus, status="Failed", top_k=5)
    print([run.run_id for run in runs])
```

`[]` means the query succeeded and no runs matched.

## Record, replay and fork

Run this separately with a write key scoped to a scratch corpus. The fork keeps the user prompt so you can try a different answer.

```python
import os
from maxq import MaxQClient, chat

corpus = os.environ["MAXQ_NAMESPACE"]
messages = [
    {"role": "user", "content": "What is 17 × 3?"},
    {"role": "assistant", "content": "51"},
]

with MaxQClient(os.environ["MAXQ_URL"], api_key=os.environ["MAXQ_API_KEY"]) as db:
    saved = chat.ingest(db, corpus, messages)
    run = db.get_run(corpus, saved.run_id)
    assert chat.messages(run) == messages
    assert db.replay(corpus, run.run_id) == run.tokens

    fork = db.fork_run(corpus, run.run_id, at_step=0)
    print(run.run_id, fork.run_id)

    batch = db.export_training_batch(corpus, [run.run_id], raw=True)
    with open(f"{run.run_id}.mqtr", "xb") as output:
        output.write(batch)
```

`chat.ingest` uses UTF-8 bytes for plain text. For training, supply the original `token_ids` on every message and pass the matching `TokenizerSpec` as `tokenizer`.

## Reference

| Task | API |
| --- | --- |
| Inspect a run | `db.get_run(corpus, run_id)` returns metadata and steps |
| Replay a range | `db.replay(corpus, run_id, start_token=0, end_token=32)` excludes the end |
| Branch | `at_step` includes the zero-based step. `at_token` takes a prefix length |
| Search | Use `query_tokens` for an exact sequence or `query_vector` for similarity |

Catch `maxq.MaxQError` and inspect `code` and `status_code`. For a 401, check the key. For a 403, check its corpus and permissions.

Optional extras include `.[numpy]` for arrays, `.[torch]` for tensors and `.[fast]` for faster integrity checks.

[Chat](./maxq/chat.py) · [Training](./maxq/training.py) · [Datasets](./maxq/dataset.py)
