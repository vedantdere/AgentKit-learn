# Contributing to aklearn

Thanks for helping improve agentKit Learn. This is experimental alpha software.
Bug reports, reproducible experiments, documentation and focused pull requests are welcome.

## Development setup

Fork and clone the repository, then create a branch from `develop`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,claude,examples]'
python -m pytest
ruff check src tests examples
python -m build
```

Python 3.10+ is supported; CI covers the declared sklearn compatibility range.
Optional tracking development uses `pip install -e '.[tracking]'`.
Most tests use synthetic data and mocked SDK calls, so they do not require API keys,
network dataset downloads or paid model requests. Run tests with `python -m pytest`.

To test real Docker execution:

```bash
docker build -t aklearn-math:local docker/math
AKLEARN_TEST_DOCKER=1 python -m pytest tests/test_sandbox.py -q
```

## Changes and pull requests

- Keep PRs focused and target `develop`. Explain the behavior change and validation.
- Add meaningful offline regression tests for fixes and new behavior.
- Preserve sklearn estimator conventions, cloning and training-mode semantics.
- Keep validation/test data out of agent tools. Training-data access must stay opt-in.
- Preserve candidate validation, explicit data sharing and Docker-only Python execution.
- Document public API changes and add a short changelog entry.
- Keep examples independently copyable, using pinned external datasets and verified hashes.
- Never commit API keys, `.env` files, private datasets, model run artifacts or sensitive weights.

For benchmark contributions, report the dataset revision, preprocessing, split seed,
training/validation/test sizes, model configuration, proposal count and test metrics.
Use identical test partitions and never tune on test results. Separate ordinary
sklearn fitting from agent-only initialization and record any agent-executed Python.
A successful toy experiment is not evidence of general superiority or guaranteed improvement.

## Reporting problems

Use GitHub issues for reproducible non-sensitive bugs. Include Python, sklearn and
aklearn versions, a minimal example, and sanitized errors. Do not include secrets,
private prompts, raw customer data or untrusted pickle attachments.

For vulnerabilities, follow [SECURITY.md](SECURITY.md), not public issues.
Contributions are distributed under the repository's MIT license. Be respectful and
constructive when reviewing work and discussing results.
