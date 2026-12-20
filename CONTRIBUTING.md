# Contributing

Thanks for helping improve the MaxQ Python SDK.

## License

By submitting a pull request, you agree that your contributions will be licensed under the [MIT License](./LICENSE).

## Requirements

- Python 3.10 or newer
- Pure standard library runtime (`dependencies = []` in `pyproject.toml`). Optional integrations belong under `[project.optional-dependencies]` and must stay guarded behind `ImportError`.

## Running checks

Run the unit tests without site-packages to verify zero runtime dependencies:

```sh
python -S -m unittest discover -s tests
```

Build and verify the wheel and README examples:

```sh
python -m pip wheel --no-deps . -w dist
python -m pip install --no-deps --force-reinstall dist/*.whl
python -I checks/package.py
python -I checks/readme.py
```

## Pull requests

Keep changes focused and add tests for behavioral changes. Do not include credentials, personal data, or proprietary fixtures in commits or test files.
