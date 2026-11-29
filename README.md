# aklearn — agentKit Learn

**An open-source initiative by [Wave Code](https://thewavecode.com).**

Wave Code conceived and initiated agentKit Learn and is the owner and maintainer
of this repository. All funding required for this project has been sponsored by
Wave Code.

agentKit Learn explores **agent-guided neural-network weights**, built on
scikit-learn. The repository folder remains `agentKit-learn`; the package and
Python namespace are **`aklearn`**.

Use the familiar sklearn MLP API, then opt into an agent powered by the **official Claude Agent SDK**. Inspired by [Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/), users can choose ordinary sklearn training, training followed by agent refinement, or agent-only weight generation from random initialization. It does not generate entire LLM checkpoints or guarantee improved accuracy.

Already have a trained MLP? See [refine supplied weights](#public-api-refine-supplied-weights)
for the Python API, or [refine a saved checkpoint](#improve-an-existing-checkpoint-without-retraining-sklearn)
for complete saved experiment bundles.

For optional experiment logging, see [W&B and TensorBoard tracking](#optional-wb-and-tensorboard-tracking).
Both are disabled by default and can be enabled independently.

## Project status and community

Using a coding assistant? See [AGENTS.md](AGENTS.md) for setup, testing and run
commands shared by Codex, Claude Code and other agents. [CLAUDE.md](CLAUDE.md)
points to the same guide.

**The current 0.1.0 codebase is experimental alpha software. PyPI publication is
planned for later.** See [CHANGELOG.md](CHANGELOG.md) for project changes, [CONTRIBUTING.md](CONTRIBUTING.md) for development and pull requests,
[SECURITY.md](SECURITY.md) for private vulnerability reporting, and
[RELEASING.md](RELEASING.md) for future PyPI Trusted Publishing instructions.

## Install locally

Python 3.10+, scikit-learn 1.7–1.9.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,claude,examples]'
python -m pytest
python examples/linear_recovery.py
```

The `claude` extra installs the Agent SDK. Base installation (`pip install -e .`) works offline after dependencies are installed and does not require an LLM account. This repository has not been published to PyPI yet.

## Real dataset examples

Independent, copyable single-file examples with dataset-specific READMEs (no shared example helper or metadata dependency):

- [Binary classification](examples/binary_classification/README.md): Breast Cancer Wisconsin, two labels.
- [Multiclass classification](examples/multiclass_classification/README.md): Iris, three species.
- [Regression](examples/regression/README.md): Auto MPG, numerical fuel economy.

```bash
python -m pip install -e '.[examples]'
python examples/binary_classification/train.py
python examples/multiclass_classification/train.py
python examples/regression/train.py
```

Defaults use sklearn mode without model calls. The official `huggingface_hub` library downloads CSVs at pinned revisions into its external cache; checksums are verified and datasets are not committed to Git. Complete run bundles
also save parsed data under the ignored `artifacts/` directory. Each example also supports hybrid/agent-only modes, opt-in training samples, tool agents, offline CSV input and JSON reports. See the [examples guide](examples/README.md) for setup and evaluation details.

## Replace the MLP import

```python
# Before:
# from sklearn.neural_network import MLPClassifier, MLPRegressor

# After:
from aklearn.neural_network import MLPClassifier, MLPRegressor

model = MLPClassifier(
    hidden_layer_sizes=(32, 16),
    activation="relu",
    solver="adam",
    max_iter=200,
    random_state=42,
)
# model.fit(X_train, y_train)
# model.predict(X_test)
# model.predict_proba(X_test)
# model.coefs_, model.intercepts_, model.classes_
```

With `agent=None`, the default, these classes delegate ordinary training to sklearn and retain its MLP constructor defaults, prediction methods, fitted attributes, sample weights, sparse inputs, cloning, pipelines and parameter search. `partial_fit` remains available for supported solvers. Multilabel classification and multioutput regression remain available without agent refinement.

```python
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from aklearn.neural_network import MLPClassifier

pipeline = make_pipeline(StandardScaler(), MLPClassifier(random_state=42))
search = GridSearchCV(
    pipeline,
    {"mlpclassifier__hidden_layer_sizes": [(8,), (16,)]},
    cv=3,
)
# search.fit(X_train, y_train)
```

**Compatibility scope:** these are replacements for sklearn's two MLP estimators, not for the entire sklearn library. Other components continue to come from `sklearn`. Agent mode adds behavior and limitations described below. No claim of complete API equivalence with future sklearn releases is made.

## Choose a training mode

Set `training_mode` on either MLP class or on the composition wrappers:

| Mode | Gradient training | Agent behavior |
| --- | --- | --- |
| `"sklearn"` | Normal sklearn training | No calls, even if an agent is supplied |
| `"hybrid"` | Train with sklearn first | Propose improvements to trained weights |
| `"agent_only"` | **None** | Propose weights starting from random initialization |
| `"auto"` (default) | Preserves existing behavior | `sklearn` without an agent; `hybrid` with an agent |

```python
from aklearn import ClaudeAgent
from aklearn.neural_network import MLPRegressor

model = MLPRegressor(
    hidden_layer_sizes=(4,),
    training_mode="agent_only",  # or "hybrid" / "sklearn"
    agent=ClaudeAgent(),
    max_trials=3,
    random_state=42,
    task="Describe the task, input features and desired relationship here.",
)
# model.fit(X_train, y_train, X_val=X_validation, y_val=y_validation)
# print(model.training_mode_, model.n_iter_, model.history_)
```

`agent_only` uses sklearn's random weight initialization and prediction machinery, but never calls its training methods, backpropagation or optimizers. The first agent request contains the initial random weights. Initialization remains the baseline: invalid, tied or worse proposals are rejected, so the final model may still contain random weights. `baseline_score_` then means the initialization score, `n_iter_` and `t_` are zero, and `loss_` is `None` because no gradient-training loss was computed.

`hybrid` and `agent_only` require an explicit agent. `agent_only` also requires `max_trials > 0`, `warm_start=False` and `early_stopping=False`. Training `sample_weight` is not supported in `agent_only`; use a custom scorer for weighted evaluation. Agent-only `partial_fit` is disabled to prevent accidental gradient training. Use another `fit` for a new initialized run. `max_iter`, solver and learning-rate parameters control gradient training only, not the number of agent proposals.

By default, no CSV rows are sent to the agent in either agent mode. It uses the supplied task description, weights, architecture and scalar validation feedback. You can explicitly opt into sampled training examples as described below. Agent-only performance is experimental and may be poor when the task cannot be inferred from that information. For generic Kaggle prediction, do not assume the agent learns the underlying relationship automatically.

Try the modes offline, without API charges:

```bash
python examples/linear_recovery.py --training-mode agent_only
python examples/linear_recovery.py --training-mode hybrid
python examples/linear_recovery.py --training-mode sklearn
```

## Enable the Claude Agent SDK

Configure SDK authentication, for example `ANTHROPIC_API_KEY`, in your environment. Do not place credentials in source code. SDK authentication and usage are subject to the configured provider/account's terms and charges.

```python
from aklearn import ClaudeAgent
from aklearn.neural_network import MLPRegressor

model = MLPRegressor(
    hidden_layer_sizes=(4,),
    random_state=42,
    training_mode="hybrid",
    agent=ClaudeAgent(),  # uses the SDK model; optionally pass model="your-model"
    max_trials=3,
    agent_validation_fraction=0.2,
    scoring="neg_mean_squared_error",
    task="Approximate the relationship between the input and target.",
)
# Explicit, consistently preprocessed validation data are recommended:
# model.fit(X_train, y_train, X_val=X_validation, y_val=y_validation)
# print(model.baseline_score_, model.best_score_, model.history_)
```

Alternatively leave `ClaudeAgent.model=None` to use the SDK's configured model. Ordinary fitting never instantiates an agent automatically. See [Claude Agent SDK Python reference](https://code.claude.com/docs/en/agent-sdk/python) for authentication and runtime requirements.

The basic `ClaudeAgent` adapter calls `query()` with a structured JSON output schema. Each proposal uses a fresh session and an empty temporary working directory, with built-in tools disabled and project/user/local settings and MCP configuration excluded. It does not grant filesystem, shell or plugin tools to the weight agent. Responses are numeric arrays, never executable code. The synchronous bridge also works in notebooks with an active event loop; `await agent.apropose(request)` is available directly.

The agent receives copied weights, architecture (including class labels and activation functions), task text and validation feedback. Dataset rows are excluded by default. If `share_training_examples=True`, sampled training inputs and true targets are also sent. **Shared examples, weights and metadata may be sensitive** and are sent to your configured model service. This library does not override the SDK/provider's logging or data-retention policies.

Both SDK adapters default to `timeout=None`: aklearn imposes **no default wall-clock deadline** on a model session. You may explicitly opt into a deadline, for example `ClaudeAgent(timeout=120)` or `ClaudeToolAgent(timeout=300)`.

aklearn does **not** set a maximum output-token count, SDK turn cap, thinking-token cap, spending cap, or output-token environment override. Model/provider limits, SDK/CLI defaults and externally configured environment settings still apply; this does not make token output unlimited. We leave these SDK settings untouched.

`max_parameters=4096` on `ClaudeAgent` limits the size of the MLP being edited, not LLM output tokens. `max_trials` counts independently evaluated proposals, not SDK turns. Tool call/forward-pass budgets, bounded tensor reads, structured output schemas and the Docker Python timeout/output/resource limits are independent application controls; they do not configure the SDK's output-token budget.

## Program weights through agent tools

Use `ClaudeToolAgent` when the agent should inspect and edit selected tensors instead of printing complete weight arrays:

```python
from aklearn import ClaudeToolAgent
from aklearn.neural_network import MLPRegressor

agent = ClaudeToolAgent(
    max_parameters=1_000_000,
    max_tool_calls=100,
    max_forward_calls=25,
    enable_python=False,  # turn on only after preparing the Docker runtime below
)
model = MLPRegressor(
    hidden_layer_sizes=(16,),
    training_mode="agent_only",
    agent=agent,
    share_training_examples=True,
    max_training_examples=16,
    max_trials=2,
    random_state=42,
    task="Infer the numerical input-to-target relationship from the shared examples.",
)
# model.fit(X_train, y_train, X_val=X_validation, y_val=y_validation)
# print(model.history_, agent.last_tool_history_)
```

| Agent tool | Function |
| --- | --- |
| `get_architecture` | Structure, shapes, checkpoints and remaining budgets |
| `read_weights` | Bounded slices of selected weight matrices or bias vectors |
| `write_weights` | Atomically replace one matrix/vector, preserving shape |
| `edit_neuron` | Update its incoming column, bias and/or outgoing row |
| `inspect_activations` | Selected post-activation neuron values and statistics |
| `run_forward` | Predictions/probabilities on supplied inputs or shared training inputs |
| `execute_python` | NumPy array manipulation inside the optional Docker math runtime |
| `compare_checkpoints` | Changed-parameter counts, L2 norms and maximum differences |
| `rollback` | Restore a retained checkpoint or the preceding state |
| `export_model` | Export candidate weights and architecture as a non-pickle NPZ artifact |

The SDK exposes these as an in-process MCP server, with built-in filesystem/shell tools disabled. Tool mode does not place the full weight tensors in the model prompt. All edits affect **a private candidate**, never the fitted model or original request. After the tool session completes, aklearn applies its existing validation gate: only a valid proposal that improves the holdout score is accepted.

`run_forward` and `inspect_activations` share a default 25-call budget per proposal, at most 128 input rows per call, and an intermediate activation-size limit. They accept agent-constructed `X` or the explicitly shared training sample. They have no handle to the original dataset, validation/test inputs, validation targets or scorer. Classification predictions use the architecture's display labels; probabilities retain sklearn class order. Parameter comparison is not an accuracy evaluation.

Reads return at most `max_read_values` values (default 4,096). Layer/neuron indices start at zero. Eight checkpoints, including initialization, are retained by default; older edits expire. The call budget includes failed calls. The outer `max_trials` and validation feedback are unchanged; these tool budgets reset for each proposal. `last_tool_history_` contains tool names and success flags for the most recent proposal.

### Docker-only mathematical Python

Build the math image once with Docker running:

```bash
docker build -t aklearn-math:local docker/math
```

Then opt in:

```python
agent = ClaudeToolAgent(enable_python=True, python_timeout=10)
```

Inside `execute_python`, the agent gets `np`, `coefs` and `intercepts`, with NumPy arrays loaded from a binary checkpoint. For example, it can submit:

```python
coefs[0][:] *= 0.95
intercepts[0][:] = np.clip(intercepts[0], -1, 1)
print("Adjusted the first layer")
```

The host never executes this code. It runs as an unprivileged user inside a container with networking disabled, a read-only root filesystem/input mount, dropped capabilities, process/CPU/memory limits, bounded tmpfs storage, output limits and a timeout. The container receives no provider credentials or Docker socket. Only code and candidate tensors are mounted; training examples are not automatically mounted. Returned tensor names, archive sizes, NPY headers, dtypes, shapes and finite values are checked before any candidate commit. Errors/timeouts leave the prior candidate unchanged. There is **no host-Python fallback**, and runtime image pulls are disabled.

Docker requires a trusted daemon/image and is not a guarantee against kernel/container escapes. For stronger isolation or untrusted multi-user hosting, use a dedicated execution service or VM-backed sandbox. The tool prompt prohibits gradient-descent training loops, and the math image contains NumPy, not sklearn/PyTorch. Arbitrary Python can still implement a learning algorithm; gradient-free behavior of agent-authored Python is an instruction, not an enforced mathematical guarantee. The estimator itself does not invoke gradient training in `agent_only` mode.

Test the container without model/API calls:

```bash
AKLEARN_TEST_DOCKER=1 python -m pytest tests/test_sandbox.py -q
```

Run a Claude tool session (makes model requests):

```bash
python examples/claude_refinement.py --tool-agent --enable-python --training-mode agent_only --share-training-examples
```

Or run a deterministic, SDK-free tool demonstration:

```bash
python examples/tool_programming.py
```

### Candidate exports

`export_model` creates a weight checkpoint, not a pickled sklearn estimator or an automatically approved final model. Export artifacts remain in `agent.last_exports_` as bytes until the most recent proposal is replaced. A tool cannot choose a host destination. Save an artifact explicitly from your own code:

```python
from pathlib import Path

Path("artifacts").mkdir(exist_ok=True)
# After the agent called export_model:
# agent.save_export("candidate-1.npz", "artifacts/candidate.npz")
```

Existing files are never overwritten. NPZ metadata labels exports `unvalidated_candidate`, because the outer validation decision happens afterward; an exported candidate may be rejected. The selected fitted model's weights remain available through `model.get_weights()`.

## Share training inputs and targets (opt-in)

```python
from aklearn import ClaudeAgent
from aklearn.neural_network import MLPRegressor

model = MLPRegressor(
    hidden_layer_sizes=(4,),
    training_mode="agent_only",  # also supported in hybrid mode
    agent=ClaudeAgent(),
    share_training_examples=True,  # default False: explicit permission to share rows
    max_training_examples=16,      # positive row limit; default 16
    random_state=42,
    task="Infer the relationship between these numerical features and the target.",
)
# model.fit(X_train, y_train, X_val=X_validation, y_val=y_validation)
```

The agent request includes an optional `training_examples` object:

```json
{"X": [[0.1, 0.5], [0.3, 0.7]], "y": [12.0, 18.0]}
```

Rows are sampled uniformly without replacement **after** the internal training/validation split, or directly from the training `X, y` when validation is supplied separately. The sample contains at most `max_training_examples` rows, capped by the training partition size. The same sample is reused across trials; an integer `random_state` makes selection reproducible. Each request receives its own copy.

Inputs are in the model input space: if preprocessing standardized your features, the agent sees those standardized values. Targets retain their original labels or numeric values, including multioutput regression targets. DataFrame column names are included as `feature_names` when available at the MLP boundary. Sparse inputs are densified only for the selected rows; wide datasets can still create large prompts despite the row limit.

The sampler never selects rows from `X_val, y_val` or the internal validation partition. Keep your test set outside `fit` and do not include holdout rows in the supplied training data; the library cannot detect a caller passing test rows as training rows. Reusing validation scores across many proposals can still overfit validation feedback.

This setting works with both Claude SDK and HTTP agents, and with the composition wrappers. `sklearn` mode never calls the agent or shares examples. With sharing off, the `training_examples` field is omitted from adapter prompts. Opting in may send personal or proprietary row values to the configured model provider; no automatic redaction is performed, and provider retention policies still apply. Without the separate training-data tool opt-in below, neither adapter receives a dataset-reading tool. The tool adapter can optionally access the complete training partition only.

Run the opt-in Claude example (makes model requests):

```bash
python examples/claude_refinement.py --training-mode agent_only --share-training-examples --max-training-examples 16
```

## Training-data batches, queries and hard examples

Enable `ClaudeToolAgent(allow_training_data_tools=True)` to let the agent actively
inspect the **complete training partition** rather than only a fixed prompt sample.
This is off by default and does not grant access to validation or test rows.

| Tool | Behavior |
| --- | --- |
| `next_training_batch(batch_size=16, reset=False)` | Page through training rows with a session cursor; return local training row IDs, model-space X and true y. |
| `query_training_data(filters=[], limit=16, offset=0)` | Filter training rows using AND conditions over numeric feature indices or targets; page through matches. |
| `inspect_training_errors(limit=16, offset=0, only_misclassified=False)` | Rank training rows by current-candidate per-row log loss (classification) or mean squared error (regression); include targets, predictions and errors. |

A query condition is `{"field": "feature", "feature": 0, "op": "ge", "value": 1.0}`
or `{"field": "target", "op": "eq", "value": "Iris-virginica"}`. Operators are
`eq`, `ne`, `gt`, `ge`, `lt`, `le`; arbitrary SQL/Python expressions are not evaluated.
Feature values are already imputed/scaled/encoded; regression targets may also be
standardized. Row IDs are local to the training partition, not original CSV IDs.
Target-column filters currently require a single target per row.

Error rankings are tied to the current candidate checkpoint and refreshed after
edits/rollback. Classification can return only misclassified rows. These are
**training failures**, never test failures. A full scan evaluates training rows in
bounded chunks and consumes the existing forward-call budget; if that budget
cannot cover all training rows the tool fails instead of reporting a partial
ranking as a complete one. Returned pages also respect row/value/tool-call budgets.

Example using the regression script:

```bash
python examples/regression/train.py \
  --training-mode agent_only --agent tools --enable-python \
  --model "$AKLEARN_MODEL" \
  --allow-training-data-tools \
  --share-training-examples --max-training-examples 16 --max-trials 1 \
  --compare-baseline --output artifacts/regression/agent_only_python.json
```

`--max-training-examples 16` still controls the initial prompt sample. The separate
`--allow-training-data-tools` flag permits additional bounded tool queries across
all training rows. The agent chooses when to call these tools. This flag also works
with binary/multiclass examples and the checkpoint-refinement command.

For the Python API:

```python
from aklearn import ClaudeToolAgent, refine_weights

agent = ClaudeToolAgent(model="your-model", allow_training_data_tools=True,
                        enable_python=True)
result = refine_weights(fitted_mlp, agent=agent,
                        X_train=X_train, y_train=y_train,
                        X_val=X_val, y_val=y_val,
                        scoring="neg_mean_squared_error", max_trials=3)
```

Native aklearn `fit` supplies only its actual training partition. `refine_weights`
requires caller-supplied independent `X_train`/`y_train` for this opt-in;
`refine_checkpoint` reuses its saved training split. Validation remains the host's
acceptance check and the final test evaluation uses the entire untouched test set.
Tools are registered but return an explicit opt-in error when access is disabled.
Training rows returned through tools may be transmitted to the configured model
provider and recorded in run artifacts, independently of the initial sample limit.

## Saved models and complete experiment bundles

The binary classification, multiclass classification and regression scripts now
save a unique run directory automatically, even without `--output`. The default is
`artifacts/<task>/runs/<UTC timestamp>-<unique ID>/`. Use `--artifact-dir /path/to/runs`
to choose another parent directory. `--output` still writes the convenience metrics
JSON; the report's `artifacts` field points to the complete run. Existing run folders
are never reused or overwritten.

Each successful run includes:

| File | Contents |
| --- | --- |
| `model.joblib` | Final selected MLP plus fitted preprocessing, feature order and optional target scaler |
| `weights.npz`, `weights.json` | Final selected weight matrices and bias vectors |
| `architecture.json`, `model-parameters.json` | Layer sizes, activation functions, class order, selected trial and estimator configuration |
| `metrics.json`, `trials.json` | Test metrics, validation scores, acceptance/rejection decisions and errors |
| `data.npz`, `schema.json` | Parsed raw features/targets, prepared splits, exact split indices and feature names |
| `checkpoints/` | Each proposal's input request, starting weights, candidate weights, each tool call’s arguments/results and weight snapshot, tool history and any tool exports |
| `sdk-events.jsonl` | Original SDK events received during proposals, including partial text/tool events when provided |
| `sklearn-reference.joblib`, `sklearn-reference-weights.npz` | Separate reference model when `--compare-baseline` is enabled |
| `dummy.joblib` | Fitted dummy comparator with matching preprocessing |
| `train.py`, `source/` | Example script and current aklearn Python source snapshot, including uncommitted changes |
| `run.json`, `runtime.json`, `dependencies.json`, `requirements.txt` | Configuration, dataset identity/hash, timestamps, run status, source commit when available and installed versions |
| `manifest.json`, `README.txt` | File checksums, format version and loading instructions |

Before each agent proposal, the request and starting weights are written to disk.
Returned candidates are saved before validation, so rejected candidates remain
inspectable. `trials.json` identifies accepted trials; only `model.joblib` and the
root weight files represent the final selected model. Failed runs retain written
records and a `failure.json`; an interrupted process may leave status `running`
and no completed manifest. Candidate NPZ files require the matching fitted bundle for preprocessing and
architecture. The refinement command below starts a new agent run, rather than
resuming a partially executed SDK session.

Load a completed bundle without LiteLLM, API keys, Docker or another agent call:

```python
from pathlib import Path
import numpy as np
from aklearn.artifacts import load_bundle

run = Path("artifacts/binary_classification/runs/YOUR_RUN_DIRECTORY")
model = load_bundle(run, trusted=True)
with np.load(run / "data.npz", allow_pickle=False) as data:
    raw_rows = data["X"][:5]
print(model.predict(raw_rows))
print(model.predict_proba(raw_rows))  # classification only
```

For new inputs, supply a 2D raw feature array in `schema.json` order, or a DataFrame
with the raw feature names. The bundle applies the saved imputer/scaler/encoder;
do not preprocess twice. Regression bundles return predictions in original target
units. On another machine, match the recorded Python/sklearn/NumPy versions and
install aklearn (the captured `source/` can be installed with `pip install ./source`
when its project files are present). `requirements.txt` records installed versions
without copying environment variables, credential files or editable installation
URLs. Reproducing an LLM run exactly is not guaranteed even with the same seed.

Joblib uses pickle and can execute code: load only trusted artifacts with
`trusted=True`. The loader checks the manifest before deserialization; checksums
detect corruption, not a malicious bundle author. Run folders contain the parsed
dataset and raw SDK/tool records, potentially including sensitive shared content.
They are ignored by Git; review contents and dataset licensing before sharing.
SDK events do not expose provider-hidden internals; no events from previous runs
can be reconstructed. These bundles are currently produced by the dataset examples;
custom library workflows can use `ExperimentRecorder` explicitly.

## Public API: refine supplied weights

Use `refine_weights` directly with any **fitted sklearn or aklearn MLPClassifier /
MLPRegressor**. It returns a `RefinementResult` containing a separate fitted model,
selected `WeightSnapshot`, initial/best validation scores and trial history. The
original estimator remains unchanged and no `fit()` or solver is called.

```python
import os
from aklearn import ClaudeToolAgent, refine_weights

# fitted_mlp is your existing fitted sklearn/aklearn MLP.
# X_val and optional X_train must already use its fitted preprocessing.
result = refine_weights(
    fitted_mlp,
    weights={
        "coefs": [w.tolist() for w in fitted_mlp.coefs_],
        "intercepts": [b.tolist() for b in fitted_mlp.intercepts_],
    },
    agent=ClaudeToolAgent(model=os.environ["AKLEARN_MODEL"], enable_python=True),
    X_val=X_val,
    y_val=y_val,
    scoring="neg_log_loss",  # regression: e.g. neg_mean_squared_error
    max_trials=3,
    task="Improve probability predictions while preserving the network architecture.",
)
print(result.baseline_score, result.best_score)
print(result.history)
refined_model = result.model
predictions = refined_model.predict(X_test)
```

Supported `weights` values are `WeightSnapshot`, a dictionary with exactly `coefs`
and `intercepts`, or a JSON/NPZ file path. `weights=None` uses the estimator's current
weights. NPZ files use `coefs_0`, `intercepts_0`, etc.; JSON uses the dictionary format.
To pass a weight file directly:

```python
result = refine_weights(
    fitted_mlp,
    weights="weights.npz",  # or "weights.json" / a WeightSnapshot
    agent=agent,
    X_val=X_val,
    y_val=y_val,
    scoring="neg_log_loss",
)

# Save the selected weights and biases as portable JSON.
import json
from pathlib import Path

Path("refined-weights.json").write_text(
    json.dumps(result.weights.to_dict(), indent=2), encoding="utf-8"
)
```

The JSON contains weights and biases only. Keep the fitted model architecture,
class mapping and preprocessing alongside it for later inference.

To share sampled training examples, explicitly add `share_training_examples=True`,
`X_train=X_train`, `y_train=y_train` and `max_training_examples=16`. Validation data
is used only by the host scorer, never included in agent requests. Callers must
supply independent training/validation partitions. Higher scores are better;
`min_improvement` sets the acceptance margin. `on_agent_error="raise"` is the default;
`"skip"` records failed trials and continues. Shape/dtype/finite checks apply before
weight replacement. The returned model preserves its original estimator type;
`additional_gradient_iterations` is zero.

Weights alone cannot specify feature meanings, class labels or preprocessing:
the fitted estimator provides that context, and the caller supplies data in the
same input/target space. This API does not fit or save a preprocessor. Use the result
for inference; optimizer state is not rebuilt for continuing `partial_fit` after
weight edits. Save your preprocessing alongside the result if persisting it.
For automatic full run recording using saved bundles, use the public
`from aklearn import refine_checkpoint` API described next; it delegates weight
selection to the same `refine_weights` implementation.

## Improve an existing checkpoint without retraining sklearn

The same feature is directly available in Python:

```python
import os
from aklearn import ClaudeToolAgent, refine_checkpoint

report = refine_checkpoint(
    "path/to/run/sklearn-reference.joblib",
    weights="path/to/run/sklearn-reference-weights.npz",  # optional override
    agent=ClaudeToolAgent(model=os.environ["AKLEARN_MODEL"], enable_python=True),
    trusted=True,  # only for a bundle you trust
    max_trials=3,
    share_training_examples=True,
    artifact_dir="artifacts/refinements",
)
print(report["validation"])
print(report["artifacts"])  # new complete bundle; original files stay unchanged
```

This API returns a metrics/report dictionary and saves a new complete run.
`refine_weights` returns an in-memory `RefinementResult` instead.
Install `aklearn[claude]`, configure SDK/LiteLLM authentication and build the Docker
math image before using `enable_python=True`.

Use `examples/refine_checkpoint.py` to pass saved weights to the Claude tool agent.
It loads a trusted completed run, reuses its fitted preprocessing and exact data
splits, and edits copies of its current weights. It never calls `fit()` or initializes
a new MLP. For the sklearn reference produced by `--compare-baseline`:

```bash
source .venv/bin/activate
source .env.local
RUN="artifacts/binary_classification/runs/YOUR_RUN_DIRECTORY"
python examples/refine_checkpoint.py \
  --checkpoint "$RUN/sklearn-reference.joblib" \
  --weights "$RUN/sklearn-reference-weights.npz" \
  --trust-checkpoint \
  --model "$AKLEARN_MODEL" \
  --enable-python \
  --share-training-examples --max-training-examples 16 \
  --max-trials 3
```

`--weights` is optional: without it, the command uses the weights inside the chosen
joblib model. To improve the agent's selected final model instead, use
`--checkpoint "$RUN/model.joblib"` without the sklearn weight override. Do not mix
NPZ files from unrelated runs: matching shapes alone do not establish that feature
order, preprocessing or class mappings match.

Weights alone cannot reproduce predictions without the architecture, fitted
preprocessing and class/target mapping; hence the accompanying bundle is required.
This also works for the multiclass and regression bundles. Test data is evaluated
after all proposals and is not sent to the agent. Only improvements in the stored
validation objective are accepted, not necessarily in test accuracy. Repeated
selection against the same validation set can overfit it.

Results go to a unique `refinements/` run directory by default (or use
`--artifact-dir`). The original checkpoint remains unchanged. The report records
`parent_checkpoint`, `additional_gradient_iterations: 0`, scores and saved artifact
path. Inherited `gradient_iterations` counts belong to the parent training, not to
this agent refinement. Docker must be running with the built math image when
`--enable-python` is used. This command makes model requests.

## Optional W&B and TensorBoard tracking

Experiment tracking is **off by default**. Select `--tracking none`, `wandb`,
`tensorboard`, or `both` on any dataset example or the checkpoint-refinement CLI.
`none` imports neither optional backend and creates no tracker directory, even
when W&B environment variables are configured. Existing model bundles and console
progress work independently of these backends.

Choose a tracking preference:

| Preference | CLI arguments | Destination |
| --- | --- | --- |
| Off (default) | `--tracking none` | No tracker run or event files |
| TensorBoard | `--tracking tensorboard` | Local TensorBoard event files |
| W&B offline | `--tracking wandb --wandb-mode offline` | Local W&B run, no cloud sync |
| W&B online | `--tracking wandb --wandb-mode online` | Authenticated W&B project |
| Both locally | `--tracking both --wandb-mode offline` | TensorBoard and offline W&B |

Install only what you want:

```bash
python -m pip install -e '.[tensorboard]'  # local event files plus viewer
python -m pip install -e '.[wandb]'        # W&B only
python -m pip install -e '.[tracking]'     # both
```

Use the current environment's usual `.[examples,claude]` extras for dataset/agent
runs as well. TensorBoard uses tensorboardX; PyTorch/TensorFlow are not required.
Append the desired tracking arguments to your normal training command:

```bash
# Local TensorBoard events.
python examples/regression/train.py --training-mode sklearn \
  --tracking tensorboard --tracking-dir artifacts/tracking

# W&B stored locally, without syncing this run to the cloud.
python examples/regression/train.py --training-mode sklearn \
  --tracking wandb --wandb-mode offline --wandb-project aklearn \
  --run-name regression-baseline

# Both backends; W&B remains offline in this example.
python examples/regression/train.py \
  --training-mode agent_only --agent tools --enable-python \
  --model "$AKLEARN_MODEL" --share-training-examples --max-trials 1 \
  --compare-baseline --output artifacts/regression/agent_only_python.json \
  --tracking both --wandb-mode offline --wandb-project aklearn \
  --tracking-dir artifacts/tracking --run-name regression-agent

# Disable both explicitly.
python examples/regression/train.py --training-mode sklearn --tracking none
```

For online W&B tracking, authenticate separately with `wandb login` (or the W&B
SDK's supported credential configuration) and use `--tracking wandb --wandb-mode online`.
Optional `--wandb-entity`, `--wandb-project` and `--run-name` select your workspace,
project and label. `--wandb-mode disabled` turns off W&B even with `--tracking both`,
while TensorBoard stays enabled. Online tracking is never selected implicitly by
aklearn; selecting W&B explicitly uses online mode unless you specify otherwise.

Open the local TensorBoard UI:

```bash
tensorboard --logdir artifacts/tracking --port 6006
```

Visit `http://localhost:6006`. Each tracking session has a unique directory printed
by the dataset CLI. Tracker logs are separate from immutable model bundle manifests.

The adapters log aggregate test/baseline metrics, initial validation score, each
trial's score/acceptance/error, best score, and fit completion/iteration counts.
Individual fits (including the comparison baseline) use separate `fit_1`, `fit_2`,
etc. series. Existing sklearn `loss_curve_` values are logged after a fit completes;
sklearn does not expose live per-epoch callbacks here. LBFGS may have only a final
loss. Agent refinement does not report a parent's loss curve as newly trained
epochs and records zero additional gradient iterations.

For library use, a context enables tracking without modifying estimator parameters:

```python
from aklearn import ExperimentTracker

with ExperimentTracker(
    backends=("wandb", "tensorboard"),
    wandb_mode="offline",
    project="aklearn",
    name="my-training-run",
    log_dir="artifacts/tracking",
    config={"seed": 42, "training_mode": "hybrid"},
) as tracker:
    model.fit(X_train, y_train, X_val=X_val, y_val=y_val)
    tracker.log({"test/score": model.score(X_test, y_test)})
```

The context also instruments `refine_weights(...)` and refinement invoked through
`refine_checkpoint(...)`. Plain external sklearn estimators can log metrics through
`tracker.log`; automatic fit instrumentation applies to aklearn estimators. Native
composition wrappers delegate to these instrumented estimators. Tracking clients
are held in context-local state, never attached to saved/deep-copied models.

Backend initialization errors (including missing extras or failed authentication)
fail explicitly before training starts. Later logging errors warn and disable the
failed backend without rejecting a model proposal. Writers/runs are closed on
normal completion and failures. These adapters submit scalar metrics and an explicit
CLI configuration allowlist; they do not upload model bundles, datasets, predictions,
raw SDK messages or prompts. User-supplied library `config` is explicit input; avoid
putting secrets there. W&B may collect its normal run/system metadata. aklearn disables
W&B code/Git capture but does not override provider privacy policies.

API references: [W&B initialization source](https://github.com/wandb/wandb/blob/main/wandb/sdk/wandb_init.py),
[tensorboardX writer](https://github.com/lanpa/tensorboardX/blob/master/tensorboardX/writer.py).

## Live progress and agent events

`ClaudeAgent` and `ClaudeToolAgent` default to `verbose=True`. They request partial
Claude Agent SDK messages and render text deltas continuously as an `Assistant ›` response, with proposal timing, tool
start/completion, initial validation scores, and each trial's accepted/rejected
score. Final SDK events report turn count and cost when supplied by the provider.
This adds no SDK token, turn, spending or timeout limit.

All three dataset examples show dataset loading/verification, preprocessing and
experiment progress by default. Interactive terminals get an animated loader
with elapsed time; redirected logs use plain stage messages. Progress goes to
stderr so the JSON report on stdout remains usable. For example:

```bash
source .env.local  # your local LiteLLM configuration, if configured
python examples/binary_classification/train.py \
  --training-mode agent_only --agent tools --model "$AKLEARN_MODEL" \
  --share-training-examples --compare-baseline \
  --output artifacts/binary_classification/agent_only.json
```

Use `--quiet` on a dataset example or `verbose=False` on either agent to suppress
progress. sklearn's own estimator `verbose` parameter retains its original default
and meaning; normal sklearn-only library usage stays quiet.

The renderer avoids per-delta event-name spam and suppresses duplicate completed
assistant messages. Providers without partial text events fall back to completed
text. Loaders pause while text is streaming, and terminal control sequences in
model text are filtered.

Tool arguments/results, raw prompts and thinking/signature blocks are not dumped.
Assistant text is displayed as generated and can contain information from the
shared training examples or weights; treat saved terminal logs accordingly. To consume the full SDK stream in your own UI, pass a synchronous
callback; it receives each original SDK message, including partial deltas:

```python
from aklearn import ClaudeToolAgent

agent = ClaudeToolAgent(model="your-litellm-model", event_callback=on_sdk_event)
# Define on_sdk_event(message) in your application before constructing the agent.
```

The callback runs inline: keep it fast, and handle any sensitive content before
saving or displaying raw events. Callback exceptions propagate through the normal
agent error policy. No raw event history is accumulated by the adapter.

## How agent refinement works

1. Train the sklearn baseline in `hybrid`, or initialize random weights without training in `agent_only`.
2. Ask the agent for complete `coefs` and `intercepts` arrays.
3. Check every tensor's layer count, shape, real-valued dtype and finiteness.
4. Evaluate a model copy on validation data.
5. Accept only a strict improvement; ties and worse proposals leave the selected weights unchanged.

Sklearn scoring always maximizes: use negative error scorers where appropriate. `min_improvement` adds a required score margin. `on_agent_error="raise"` fails immediately; `"skip"` records the exception type and continues. `get_weights()` returns a copied `WeightSnapshot`, with JSON-compatible `to_dict()`/`from_dict()`.

`agent_validation_fraction` controls the agent's internal holdout. The existing sklearn `validation_fraction` parameter **keeps its original early-stopping meaning**. With no agent and no explicit validation set, all supplied rows are used for normal training.

## Custom agents and existing wrappers

Implement `propose(WeightRequest) -> WeightSnapshot` to use a custom proposal strategy. The deterministic [linear recovery example](examples/linear_recovery.py) demonstrates acceptance and held-out testing without calling an LLM; it is not evidence of LLM performance.

The original composition interfaces, `aklearn.AgentMLPClassifier(estimator=...)` and `aklearn.AgentMLPRegressor(estimator=...)`, remain available. They use `validation_fraction` for the agent holdout and expose the selected underlying model through `estimator_`. Prefer `aklearn.neural_network` for import-replacement usage. `ChatCompletionAgent` is retained as an alternative OpenAI-compatible HTTP adapter; `ClaudeAgent` provides JSON proposals and `ClaudeToolAgent` provides scoped tool-based proposals through the official SDK.

## Evaluation and limitations

- Agent mode currently supports binary/multiclass classification and numeric regression. Multilabel classification can use ordinary `agent=None` training.
- Agent weight edits invalidate assumptions in the baseline optimizer state. Agent refinement requires `warm_start=False`; `partial_fit` is rejected after an accepted edit and always in `agent_only`. Fresh `fit` is supported. Ordinary training with no agent preserves sklearn's warm-start/incremental behavior.
- Attributes such as `loss_`, `loss_curve_`, `n_iter_` and early-stopping scores describe baseline training in hybrid/sklearn modes; agent-only training attributes are described above. Use `best_score_` and `history_` for subsequent agent evaluation.
- An internal holdout is not used for gradient training or weight initialization and is not folded back into training afterward. Retraining would overwrite the edits.
- Split training, validation and test sets explicitly for controlled experiments. Fit preprocessing only on training data and transform the other sets consistently. A preprocessing pipeline fitted before an internal agent split can leak validation statistics. Internal validation scores are unweighted, even when training uses sample weights; a custom scorer can implement another evaluation policy.
- Repeated proposals can overfit validation feedback. Compare against an untouched test set, multiple random seeds and an equal-budget training baseline.
- Full JSON weights are expensive: the SDK adapter defaults to 4,096 parameters. Training examples are opt-in; even with examples, arbitrary tasks may not improve. No real-LLM performance benchmark is claimed.

See [sklearn estimator conventions](https://scikit-learn.org/stable/developers/develop.html) and [MLP documentation](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html).

## Development

```bash
ruff check src tests examples
pytest
python -m build
```

Agent-only initialization uses isolated sklearn private initialization hooks because no public initialize-only API exists. Compatibility tests cover supported sklearn versions, and CI exercises that version range. SDK tests mock the model interaction and verify real tool registration/options without starting a paid request. The Claude extra pins MCP 1.x because the tested SDK tool-server implementation uses that API. A separate CI job builds the Docker math image and runs the opt-in runtime integration test. Without Docker, that one test is skipped rather than treated as a successful runtime check. Contributions should include deterministic offline regression tests. Never commit secrets, sensitive datasets or sensitive weights.

MIT licensed. A Wave Code open-source project.
