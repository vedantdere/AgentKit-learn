# Regression: Auto MPG

Predict fuel economy in miles per gallon using `aklearn.neural_network.MLPRegressor`.

## Dataset and source

- [Hugging Face: scikit-learn/auto-mpg](https://huggingface.co/datasets/scikit-learn/auto-mpg).
- CSV: `auto-mpg.csv`; pinned revision `5df91be3ec941e3ce0e9e214d0be2d208bcb6b05`.
- 398 rows; target `mpg`.
- Six numeric inputs: `cylinders`, `displacement`, `horsepower`, `weight`, `acceleration`, `model year`; categorical input: `origin`.
- `car name` is excluded. The CSV has six missing horsepower entries represented by `?`.
- The mirror's card labels its license **Apache 2.0** and attributes the source to UCI/StatLib. Dataset terms remain separate from aklearn's MIT code license.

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
python examples/regression/train.py --download-only
```

The training command also downloads automatically when needed. `--offline` uses only already cached Hub files. Custom `--cache-dir` paths must be outside the repository.

## Install and run

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[examples]'
python examples/regression/train.py --output artifacts/regression/sklearn.json
```

This downloads/caches the pinned CSV and runs normal sklearn training, without model requests. Use `--offline` after the initial download.

## Preprocessing and target units

At seed 42 there are 238 training, 80 validation and 80 test rows.

1. Split before fitting any preprocessing.
2. Median-impute and standardize the six numeric features using training data.
3. Impute/one-hot encode `origin` using training categories; unseen future categories are ignored by the encoder.
4. Standardize the target using **training MPG values only**.

The verified dataset yields nine transformed input coordinates (six numeric plus three origin indicators). The default MLP is `9 → 4 → 1`, with a linear output, lbfgs and at most 500 gradient iterations. Target standardization helps keep the regression weight problem numerically manageable.

The MLP and agent operate on **standardized MPG**. Predictions are inverse-transformed before test metrics are calculated, so MAE and RMSE are reported in actual MPG units. An agent receiving shared examples sees standardized inputs and standardized targets, not raw MPG values; the task prompt explains this.

## Run with the Claude agent

```bash
python -m pip install -e '.[examples,claude]'
export ANTHROPIC_API_KEY="your-key"

python examples/regression/train.py --training-mode agent_only --share-training-examples --max-training-examples 16 --max-trials 2 --compare-baseline --output artifacts/regression/agent_only.json
```

For sklearn training followed by agent refinement:

```bash
python examples/regression/train.py --training-mode hybrid --share-training-examples --compare-baseline --output artifacts/regression/hybrid.json
```

Agent modes make model requests. `--compare-baseline` trains a separate reference MLP; leave it off if you want no gradient-trained MLP in an agent-only run. The agent-only candidate always starts from initialization.

Use `--agent tools` for scoped tensor tools. Python array operations additionally require `--enable-python`, a running Docker daemon, and `docker build -t aklearn-math:local docker/math`.

## Interpret results

- `mae_mpg`: mean absolute error in MPG; lower is better.
- `rmse_mpg`: root mean squared error in MPG; lower is better and more sensitive to large errors.
- `r2`: coefficient of determination; higher is better, 1 is perfect and values below zero are possible.
- Validation selection uses **negative MSE on standardized MPG**, not raw MPG. Higher validation score is better.
- `dummy_test` is a predictor based on the training target mean. The optional sklearn reference uses the same transformed training partition and MLP settings as the candidate.

The validation set selects weight proposals. The test set is evaluated only after fitting and never attached to the agent. A sample of 16 examples may not describe the full relationship; agent-generated weights may fail to improve the model.

## Local CSV

```bash
python examples/regression/train.py --csv /path/to/auto-mpg.csv --offline
```

Use the exact feature/target names above, including the space in `model year`. Empty, `?` and recognized missing numeric feature values are imputed using training data. Rows with missing targets are excluded and counted in the report. Additional columns are ignored. No rows in the pinned dataset have missing MPG targets.

See [shared example options](../README.md), [pinned dataset constants in train.py](train.py) and [train.py](train.py).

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
`artifacts/regression/runs/`. Set `--artifact-dir /path/to/runs` to change the parent.
The console and report show the exact path. The `--output` JSON remains a metrics
report; the run directory also includes the actual model, fitted preprocessing,
weights, data splits, trial candidates, SDK events, dependency versions and source.
See the root README for the complete file inventory and failure behavior.

```python
from pathlib import Path
import numpy as np
from aklearn.artifacts import load_bundle

run = Path("artifacts/regression/runs/YOUR_RUN_DIRECTORY")
model = load_bundle(run, trusted=True)  # only load artifacts you trust
with np.load(run / "data.npz", allow_pickle=False) as saved:
    raw_rows = saved["X"][:5]
print(model.predict(raw_rows))
```

Pass raw feature values in `schema.json` order, without applying preprocessing
again. Regression predictions are returned in original MPG units.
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
