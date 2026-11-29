# Multiclass classification: Iris

Predict three flower species using `aklearn.neural_network.MLPClassifier` with softmax probabilities.

## Dataset and source

- [Hugging Face: scikit-learn/iris](https://huggingface.co/datasets/scikit-learn/iris).
- CSV: `Iris.csv`; pinned revision `0bda0ce801be0fa2f464ff845a9d5ceae99aad7d`.
- 150 rows; four measurements: `SepalLengthCm`, `SepalWidthCm`, `PetalLengthCm`, `PetalWidthCm`.
- Target `Species`: `Iris-setosa`, `Iris-versicolor`, `Iris-virginica`.
- The mirror's dataset card labels its license **CC0 1.0** and describes its UCI/Kaggle provenance. Follow the linked dataset terms when reusing the data.

The row identifier `Id` is excluded. This example uses the pinned Hugging Face CSV directly, not an undocumented substitution with sklearn's bundled copy.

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
python examples/multiclass_classification/train.py --download-only
```

The training command also downloads automatically when needed. `--offline` uses only already cached Hub files. Custom `--cache-dir` paths must be outside the repository.

## Install and run

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[examples]'
python examples/multiclass_classification/train.py --output artifacts/multiclass_classification/sklearn.json
```

No model/API calls are made in the default sklearn mode. The download is verified and cached; add `--offline` after the first run to require the cache.

At seed 42, stratified splits contain 90 training, 30 validation and 30 test rows. Feature medians and standardization statistics are fitted on training rows only. The default network is `4 → 4 → 3`, with softmax outputs, lbfgs and at most 500 gradient iterations.

## Run with an agent

```bash
python -m pip install -e '.[examples,claude]'
export ANTHROPIC_API_KEY="your-key"

python examples/multiclass_classification/train.py --training-mode agent_only --share-training-examples --max-training-examples 16 --max-trials 2 --compare-baseline --output artifacts/multiclass_classification/agent_only.json
```

For a trained starting point:

```bash
python examples/multiclass_classification/train.py --training-mode hybrid --share-training-examples --compare-baseline --output artifacts/multiclass_classification/hybrid.json
```

These modes make model requests. The agent sees the transformed feature order, class order and, with opt-in sharing, sampled standardized training features paired with original species labels. It never receives the test split. Candidate acceptance uses validation only.

Add `--agent tools` for the scoped neural-network tools. Add `--enable-python` only after building the math image with `docker build -t aklearn-math:local docker/math` and starting Docker.

## Metrics and comparison

- Accuracy, balanced accuracy and macro F1: higher is better.
- Multiclass log loss: lower is better. The probability columns follow `class_order`.
- Confusion matrix and per-class report: identify which species are being confused.
- Agent selection uses **negative multiclass log loss**, maximizing the score.
- `dummy_test` is a class-prior predictor; `--compare-baseline` adds a separately trained sklearn MLP using the same training partition and settings.

The agent-only candidate does not run gradient training; an explicitly requested comparison model does. Small test sets make accuracy variable, and a high classification accuracy does not guarantee calibrated probabilities. These examples do not claim that an agent will outperform sklearn.

## Local data

```bash
python examples/multiclass_classification/train.py --csv /path/to/Iris.csv --offline
```

Use the four feature names and the `Species` labels listed above. Additional columns, including `Id`, are ignored. Numeric missing feature values are imputed from training rows only; unknown target labels are rejected.

See [shared setup and evaluation details](../README.md), [pinned dataset constants in train.py](train.py) and [train.py](train.py).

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
`artifacts/multiclass_classification/runs/`. Set `--artifact-dir /path/to/runs` to change the parent.
The console and report show the exact path. The `--output` JSON remains a metrics
report; the run directory also includes the actual model, fitted preprocessing,
weights, data splits, trial candidates, SDK events, dependency versions and source.
See the root README for the complete file inventory and failure behavior.

```python
from pathlib import Path
import numpy as np
from aklearn.artifacts import load_bundle

run = Path("artifacts/multiclass_classification/runs/YOUR_RUN_DIRECTORY")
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

## Compare sklearn and agent on the complete same test split

Use the normal fixed stratified holdout, not cross-validation. Seed 42 gives
120 development rows and **30 test rows**. Within development, 90 rows are used
for fitting and 30 for agent validation/selection. The baseline and agent use the
same fitting rows, preprocessing, architecture and final test rows. Validation is
never taken from the test set. Both evaluations use **all 30 test rows**.
`--max-training-examples 16` controls only training examples shared with the LLM;
it does not limit test evaluation. The report saves every test row index, actual
label, predicted label and class probability for the agent, baseline and dummy.

```bash
# Baseline: no LLM calls.
python examples/multiclass_classification/train.py \
  --training-mode sklearn --seed 42 \
  --output artifacts/multiclass_classification/sklearn_holdout.json

# Agent plus an identical sklearn baseline on the exact same split.
python examples/multiclass_classification/train.py \
  --training-mode agent_only --agent tools --enable-python \
  --model "$AKLEARN_MODEL" --seed 42 \
  --share-training-examples --max-training-examples 16 --max-trials 3 \
  --compare-baseline \
  --output artifacts/multiclass_classification/agent_only.json
```

Compare `test` and `sklearn_reference_test` in the agent report. Their
`evaluated_rows`, `row_indices` and `actual` arrays must match. Keep the seed,
dataset, architecture and solver settings identical when comparing separate runs.
Unique complete run bundles are still saved automatically. Earlier nested-CV
reports are not comparable to this evaluation and should not be used here.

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
