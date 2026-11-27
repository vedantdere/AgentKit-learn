# aklearn — agentKit Learn

A Wave Code open-source experiment in **agent-guided neural-network weights**, built on scikit-learn. The repository folder remains `agentKit-learn`; the installable package and Python namespace are **`aklearn`**.

Use the familiar sklearn MLP API, then opt into an agent powered by the **official Claude Agent SDK**. Inspired by [Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/), users can choose ordinary sklearn training, training followed by agent refinement, or agent-only weight generation from random initialization. It does not generate entire LLM checkpoints or guarantee improved accuracy.

## Install locally

Python 3.10+, scikit-learn 1.7–1.9.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,claude]'
pytest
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

Defaults use sklearn mode without model calls. The official `huggingface_hub` library downloads CSVs at pinned revisions into its external cache; checksums are verified and no data is kept in the repository. Each example also supports hybrid/agent-only modes, opt-in training samples, tool agents, offline CSV input and JSON reports. See the [examples guide](examples/README.md) for setup and evaluation details.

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

This setting works with both Claude SDK and HTTP agents, and with the composition wrappers. `sklearn` mode never calls the agent or shares examples. With sharing off, the `training_examples` field is omitted from adapter prompts. Opting in may send personal or proprietary row values to the configured model provider; no automatic redaction is performed, and provider retention policies still apply. Neither adapter receives access to the entire dataset or a dataset-reading tool.

Run the opt-in Claude example (makes model requests):

```bash
python examples/claude_refinement.py --training-mode agent_only --share-training-examples --max-training-examples 16
```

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
