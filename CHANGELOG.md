# Changelog

## 0.1.0 — 2026-11-29

Initial experimental alpha release.

- sklearn-compatible MLPClassifier and MLPRegressor with sklearn, hybrid and agent-only modes.
- Claude Agent SDK JSON proposals and scoped tools for inspecting/editing candidate weights.
- Optional isolated Docker math execution and validation-gated proposal acceptance.
- Opt-in training batches, structured row queries and current-candidate error inspection.
- Public weight/checkpoint refinement APIs without retraining the existing MLP.
- Standalone binary classification, Iris multiclass and Auto MPG regression examples.
- Saved model/preprocessing bundles, candidate checkpoints, metrics, SDK events and integrity manifests.
- Continuous terminal text streaming and optional W&B/TensorBoard tracking, disabled by default.
- CI/test import fixes and consistent caller-configured timeout exceptions on Python 3.10+.

Agent performance is experimental; no accuracy improvement or production readiness is guaranteed.
