<img src="./maxq/wordmark.svg" width="84" alt="MaxQ">

# MaxQ Python API library

Python SDK for agent trajectories. Python 3.10+, standard library only.

```sh
# From the repository root
python -m pip install .
```

### find a failed run

Create a [read key](https://app.maxquery.dev/keys) for your corpus. Replace `training` with its name and paste the key at the hidden prompt.

```sh
export MAXQ_NAMESPACE=training
export MAXQ_API_KEY
read -rs MAXQ_API_KEY
```

Save as `runs.py` and run `python runs.py`.

```python
import os
from maxq import MaxQ

with MaxQ() as db:
    corpus = db.corpus(os.environ["MAXQ_NAMESPACE"])
    hits = corpus.search(status="failed", limit=5)
    print([hit.id for hit in hits])
    if hits:
        run = corpus.run(hits[0].id)
        print([step.role for step in run.get().steps])
```

`[]` means no runs matched.

### record, replay and fork

Use a scratch corpus with read, write, fork and export access. This forks after the prompt and saves the original run as `<run-id>.mqtr`.

```python
import os
from maxq import MaxQ, chat

messages = [
    {"role": "user", "content": "What is 17 × 3?"},
    {"role": "assistant", "content": "51"},
]

with MaxQ() as db:
    corpus = db.corpus(os.environ["MAXQ_NAMESPACE"])
    saved = corpus.ingest(messages)
    run = corpus.run(saved.id)
    record = run.get()
    assert chat.messages(record) == messages
    assert run.replay() == record.tokens

    fork = run.fork(step=0)
    print(run.id, fork.id)

    batch = run.export()
    with open(f"{run.id}.mqtr", "xb") as output:
        output.write(batch.encode_mqtr())
```

The example uses UTF-8 bytes. For training, keep the model's original token IDs and matching tokenizer. Pass `token_ids` on each message and `tokenizer` to `corpus.ingest`.

### reference

| Task | API |
| --- | --- |
| Inspect a run | `run.get()` returns metadata and steps |
| Replay a range | `run.replay(start_token=0, end_token=32)` excludes the end |
| Branch | `run.fork(step=12)` includes the zero-based step |
| Search | `corpus.search(query_tokens=ids)` for an exact sequence or `corpus.search(query_vector=vector)` for similarity |
| Export | `corpus.export([first.id, second.id])` keeps the supplied order |

Pass `base_url` or `api_key` to override the environment. `MaxQClient` remains available for direct API calls.

Set `MAXQ_URL` to override `https://api.maxquery.dev`.

### errors

Catch `maxq.MaxQError` for `code`, `status_code`, `hint` and `retryable`. If a write loses its response, check the corpus before resubmitting. A rate limit includes `retry_after_ms` when the server provides a delay.

### adapters

Optional extras include `.[numpy]` for arrays, `.[torch]` for tensors and `.[fast]` for faster integrity checks.

[Chat](./maxq/chat.py) · [Training](./maxq/training.py) · [Datasets](./maxq/dataset.py)

### license

MIT License. See [LICENSE](./LICENSE).
