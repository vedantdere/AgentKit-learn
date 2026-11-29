# Coding-agent guide for aklearn

Use this guide when working on the repository with Codex, Claude Code or another
coding assistant. Run commands from the repository root. The repository is
AgentKit-learn; the Python package/import is `aklearn`.

## Understand the two meanings of agent

- A **coding agent** helps maintain this repository and run its commands.
- The **runtime training agent** uses the official Claude Agent SDK via
  `ClaudeAgent` or `ClaudeToolAgent`, optionally pointing at LiteLLM.

Codex and other coding assistants can run these examples; this does not make them
supported aklearn runtime adapters. Do not invent a `--agent codex` option.
The supported CLI choices are `--agent claude` and `--agent tools`.

## Setup

Requirements: Python 3.10+, and Docker only when enabling the Python math tool.
Use the existing project virtual environment when available:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev,claude,examples]'
```

Editable installation uses source changes immediately; no wheel rebuild is needed
for each edit. Optional logging packages:

```bash
python -m pip install -e '.[tensorboard]'  # local TensorBoard
python -m pip install -e '.[wandb]'        # W&B
python -m pip install -e '.[tracking]'     # both
```

## Verify code without paid model calls

```bash
python -m pytest -q
ruff check src tests examples
git diff --check
python -m build
```

The normal test suite mocks SDK interactions and uses synthetic/local test data.
The real Docker test is skipped unless explicitly enabled:

```bash
docker build -t aklearn-math:local docker/math
AKLEARN_TEST_DOCKER=1 python -m pytest tests/test_sandbox.py -q
```

Do not substitute a mocked result for a real integration check in reports. State
which tests were skipped. Use the version matrix in `.github/workflows/test.yml`
as the compatibility reference.

## Run ordinary sklearn baselines

These examples download pinned public datasets through Hugging Face when not cached:

```bash
python examples/binary_classification/train.py --training-mode sklearn \
  --output artifacts/binary_classification/sklearn.json
python examples/multiclass_classification/train.py --training-mode sklearn \
  --seed 42 --output artifacts/multiclass_classification/sklearn.json
python examples/regression/train.py --training-mode sklearn \
  --output artifacts/regression/sklearn.json
```

Add `--download-only` to download/verify a dataset without training. Add `--offline`
to require existing cached data. Custom CSV inputs must match that example's schema.
Do not change the pinned revision/hash to bypass a failed integrity check.

## Configure the runtime agent

If the user already has an ignored `.env.local` containing trusted `export` lines:

```bash
source .env.local
```

Otherwise configure environment variables yourself without committing credentials:

```bash
# Example for a user-managed LiteLLM server; replace the placeholders.
export ANTHROPIC_BASE_URL="http://localhost:4000"
export ANTHROPIC_AUTH_TOKEN="YOUR_LITELLM_KEY"
export ANTHROPIC_API_KEY=""
export AKLEARN_MODEL="YOUR_CONFIGURED_LITELLM_MODEL_ALIAS"
```

For direct Anthropic use, configure the SDK's supported authentication and use an
appropriate model name. LiteLLM must already be running for the local URL above.
This repository does not start the sibling Wave application stack automatically.
Never print real keys, copy a developer's credentials into documentation, or load
untrusted shell files. Actual agent runs make model requests and may incur costs;
run them when the user's task authorizes that experiment.

## Run the tool agent with Python and save output

Build the math image once and leave Docker running:

```bash
docker build -t aklearn-math:local docker/math
```

Regression example:

```bash
python examples/regression/train.py \
  --training-mode agent_only \
  --agent tools --enable-python \
  --model "$AKLEARN_MODEL" \
  --seed 42 \
  --share-training-examples --max-training-examples 16 \
  --allow-training-data-tools \
  --max-trials 1 --compare-baseline \
  --artifact-dir artifacts/regression/runs \
  --output artifacts/regression/agent_only_python.json
```

For the other tasks, use their standalone script and output directory:

| Task | Script | Artifact directory |
| --- | --- | --- |
| Binary | `examples/binary_classification/train.py` | `artifacts/binary_classification/` |
| Multiclass | `examples/multiclass_classification/train.py` | `artifacts/multiclass_classification/` |
| Regression | `examples/regression/train.py` | `artifacts/regression/` |

`agent_only` initializes without sklearn gradient fitting. `hybrid` first fits
sklearn, then requests refinements. `--compare-baseline` fits a separate reference
using the same fitting partition and evaluates the full same test partition.
There is no nested-CV CLI in this release. Keep dataset, seed and model settings
fixed when comparing runs. The initial 16-row sample is training input, not a test
sample. Optional data tools can query additional training rows; they never receive
validation or test rows. Queries use already preprocessed model-space values.

## Reuse or refine saved weights

The report's `artifacts` field identifies a unique run directory. It contains
`model.joblib`, preprocessing, NPZ/JSON weights, data splits, trial records,
SDK/tool events and an integrity manifest. Candidate tool exports may be rejected;
use the root final model/weights for selected results.

```python
from aklearn.artifacts import load_bundle

model = load_bundle("path/to/trusted/run", trusted=True)
predictions = model.predict(raw_rows_in_saved_feature_order)
```

Only load trusted joblib/pickle files; checksums do not prove authenticity.
To improve the saved sklearn reference without retraining it:

```bash
RUN="path/to/trusted/run"
python examples/refine_checkpoint.py \
  --checkpoint "$RUN/sklearn-reference.joblib" \
  --weights "$RUN/sklearn-reference-weights.npz" \
  --trust-checkpoint \
  --model "$AKLEARN_MODEL" --enable-python \
  --allow-training-data-tools --max-trials 3
```

`--weights` is optional. Use `--checkpoint "$RUN/model.joblib"` to refine the selected
agent model instead. Weights require matching architecture, feature preprocessing
and class/target mapping. Public Python APIs are `refine_weights`,
`refine_checkpoint`, `WeightSnapshot` and `ExperimentTracker`; consult README.md
for their different return values and persistence behavior.

## Optional tracking

Append the user's preference to a training/refinement command:

```text
--tracking none
--tracking tensorboard
--tracking wandb --wandb-mode offline
--tracking both --wandb-mode offline
```

Tracking defaults to off. Online W&B requires the user's own authentication and
explicit selection. Do not start an online upload merely to verify the integration.
View local TensorBoard logs with:

```bash
tensorboard --logdir artifacts/tracking --port 6006
```

Open `http://localhost:6006`. `--quiet` controls console progress; `--tracking none`
controls tracker backends. Model/JSON artifact saving remains independent of both.

## Code map and invariants

- `src/aklearn/neural_network/`: sklearn-compatible MLPs and validation acceptance.
- `agents.py`, `claude.py`, `tool_agent.py`: agent contracts and SDK adapters.
- `tools.py`, `training_data.py`, `sandbox.py`: candidate tools, opted-in training data and Docker execution.
- `artifacts.py`, `refinement.py`: persistence and refinement without retraining.
- `progress.py`, `tracking.py`: terminal rendering and optional experiment tracking.
- `examples/`: independent dataset scripts; `tests/`: offline regression/integration tests.

Preserve sklearn cloning/signatures, existing training modes, and finite/shape
checks. Keep holdouts outside agent-visible data. Keep optional imports lazy and
tracking off by default. Do not introduce default SDK output-token, turn, spending
or proposal-timeout limits. Existing tool/resource budgets and caller-selected
proposal limits are separate controls. Never replace Docker execution with host
`exec`/`eval` or a host-Python fallback.

Do not commit `.env` files, API keys, downloaded data, sensitive weights or artifacts.
Do not overwrite existing release tags. Follow CONTRIBUTING.md and SECURITY.md;
use RELEASING.md for version/tag/publishing procedures. Report experimental results
accurately and do not promise that an agent outperforms sklearn.
