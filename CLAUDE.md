# Claude Code instructions

Read and follow [AGENTS.md](AGENTS.md) for repository setup, tests, dataset examples,
LiteLLM configuration, runtime agent commands, saved models and tracking options.
It is the shared runbook for Claude Code, Codex and other coding assistants.

Use `python -m pytest` for the test suite. Never print credentials or commit local
experiment artifacts. Do not run paid model experiments or online tracker uploads
unless the user's task calls for them.
