# Binary classification: Breast Cancer Wisconsin

Predict the dataset's two diagnosis labels with `aklearn.neural_network.MLPClassifier`.

## Dataset and source

- [Hugging Face: scikit-learn/breast-cancer-wisconsin](https://huggingface.co/datasets/scikit-learn/breast-cancer-wisconsin).
- Source described by the dataset card: UCI Breast Cancer Wisconsin Diagnostic.
- CSV: `breast_cancer.csv`; pinned revision `e41c086f1614397ce7a5660980aac421047cef5e`.
- 569 rows, 30 numeric measurement features; target `diagnosis`: `B` (benign) or `M` (malignant).
- The mirror's dataset card labels its license **CC BY-SA 4.0**. See the source card before redistributing data. Dataset licensing is separate from aklearn's MIT code license.

The loader explicitly selects the 30 mean, standard-error (`se`) and worst-value measurements. It excludes the identifier `id` and the empty trailing CSV column. This is an educational dataset experiment, not a clinical diagnostic system.

## Standalone usage

`train.py` contains all the Python code for this example: dataset constants, Hugging Face download, preprocessing, training and metrics. It imports no sibling examples or shared helper and reads no separate metadata file. Install `aklearn` and the example dependencies from the repository first; then copy this single file anywhere and run:

```bash
python train.py
python train.py --download-only
python train.py --training-mode agent_only --share-training-examples
```

The last command makes model requests and requires SDK authentication. Commands below use repository-relative paths for convenience; after copying, use `python train.py` with the same flags.

## Dataset download location

Python uses the official `huggingface_hub` library and reads its external cache (normally `~/.cache/huggingface/hub`). No data is copied into this repository. Download/verify this dataset separately with:

```bash
python examples/binary_classification/train.py --download-only
```

The training command also downloads automatically when needed. `--offline` uses only already cached Hub files. Custom `--cache-dir` paths must be outside the repository.

## Install and run

Run from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[examples]'
python examples/binary_classification/train.py --output artifacts/binary_classification/sklearn.json
```

The default downloads/caches the pinned CSV and runs sklearn training without model requests. Subsequent runs can use `--offline`. The verified dataset produces 341 training, 114 validation and 114 test rows at seed 42.

Preprocessing uses training-fitted median imputation and standardization. The default network is `30 → 4 → 1` (logistic output), with seed 42, lbfgs and at most 500 gradient iterations. No imputation/scaling statistics are learned from validation/test rows.

## Run the Claude agent

Install and configure SDK authentication:

```bash
python -m pip install -e '.[examples,claude]'
export ANTHROPIC_API_KEY="your-key"
```

Agent-only training from initialization, with an explicit sample-sharing opt-in:

```bash
python examples/binary_classification/train.py --training-mode agent_only --share-training-examples --max-training-examples 16 --max-trials 2 --compare-baseline --output artifacts/binary_classification/agent_only.json
```

Sklearn training followed by agent refinement:

```bash
python examples/binary_classification/train.py --training-mode hybrid --share-training-examples --compare-baseline --output artifacts/binary_classification/hybrid.json
```

These commands make model requests. Shared rows come only from the training partition and contain standardized features and the original B/M target. The optional comparison trains a separate reference MLP; the agent-only candidate itself still has zero gradient iterations.

For scoped tools instead of full-array JSON, add `--agent tools`. To enable the optional Python tool, first build `docker build -t aklearn-math:local docker/math` and add `--enable-python` with Docker running.

## Read the results

- **Accuracy, balanced accuracy, macro F1:** higher is better.
- **Log loss:** lower is better; it evaluates predicted probabilities, not just labels.
- **ROC AUC:** higher is better; `M` is explicitly the positive class.
- **Confusion matrix:** rows are true classes and columns are predicted classes, in the report's `class_order`.
- **Validation score:** negative log loss; higher is better. It controls candidate acceptance.

The JSON includes a per-class classification report and a prior-based dummy classifier. `--compare-baseline` adds the sklearn reference result. Test scores are computed after proposals complete and are not exposed to the agent. Accuracy alone can hide poor probability calibration or class-specific mistakes; inspect all metrics.

## Your own CSV / offline execution

```bash
python examples/binary_classification/train.py --csv /path/to/breast_cancer.csv --offline
```

Required: `diagnosis` with B/M labels and the same 30 measurement column names. Additional columns are ignored. Missing numeric feature values are imputed using training rows. The script checks required columns and labels instead of guessing a target.

See the [shared examples guide](../README.md) for data integrity, all flags, split methodology and experimental limitations. Source: [train.py](train.py).

## Live progress

Progress and continuous Claude SDK assistant text are enabled by default, with terminal
loaders, elapsed time, tool execution and validation acceptance/rejection. Logs go
to stderr; the JSON report remains on stdout. Add `--quiet` to disable progress.
Raw prompts and tool payloads are omitted. Generated assistant text may refer to
shared training data, so handle terminal logs accordingly.
Use the agent's `event_callback` API when integrating the complete SDK stream into
your own interface.

## Reuse a saved model

Every new run automatically saves a unique directory under
`artifacts/binary_classification/runs/`. Set `--artifact-dir /path/to/runs` to change the parent.
The console and report show the exact path. The `--output` JSON remains a metrics
report; the run directory also includes the actual model, fitted preprocessing,
weights, data splits, trial candidates, SDK events, dependency versions and source.
See the root README for the complete file inventory and failure behavior.

```python
from pathlib import Path
import numpy as np
from aklearn.artifacts import load_bundle

run = Path("artifacts/binary_classification/runs/YOUR_RUN_DIRECTORY")
model = load_bundle(run, trusted=True)  # only load artifacts you trust
with np.load(run / "data.npz", allow_pickle=False) as saved:
    raw_rows = saved["X"][:5]
print(model.predict(raw_rows))
```

Pass raw feature values in `schema.json` order, without applying preprocessing
again. Use model.predict_proba(raw_rows) for class probabilities.
Inference needs no agent/API calls. Use the recorded dependency versions on another
machine. The folders contain parsed dataset rows and raw SDK records: review
before sharing, and do not load untrusted joblib files. Earlier metrics-only runs
cannot be converted into trained bundles; rerun the example to save its weights.

## Let the agent inspect additional training rows

Add `--allow-training-data-tools` to a run using `--agent tools`. The agent can then
request the next training batch, filter examples by feature/target, and inspect
its current candidate's highest-error training rows. This grants access to the
complete training partition in bounded pages, beyond the initial prompt sample.
Validation and test rows remain unavailable. Queries use already preprocessed
feature/target values. Calls and weight snapshots are saved in the run artifacts.

## Tracking preferences

Append `--tracking tensorboard`, `--tracking wandb`, or `--tracking both` to enable
optional logging. Use `--tracking none` (the default) to disable it. Install the
matching optional package extra first; W&B supports `--wandb-mode offline` for local
logging, and online mode requires your own W&B authentication. Tracker files go to
unique subdirectories under `artifacts/tracking` unless `--tracking-dir` is set.
Run `tensorboard --logdir artifacts/tracking --port 6006` for the local viewer.
Model bundles and JSON reports are saved independently of tracker preferences.
