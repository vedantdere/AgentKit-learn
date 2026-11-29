# Dataset examples

Run these commands from the `agentKit-learn` repository root. Each example uses a real public Hugging Face CSV and a small MLP suitable for agent weight experiments.

| Example | Dataset | Target | Start here |
| --- | --- | --- | --- |
| Binary classification | Breast Cancer Wisconsin Diagnostic | B / M diagnosis label | [README](binary_classification/README.md) |
| Multiclass classification | Iris | Three flower species | [README](multiclass_classification/README.md) |
| Regression | Auto MPG | Miles per gallon | [README](regression/README.md) |

## Install and run without an LLM

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[examples]'

python examples/binary_classification/train.py
python examples/multiclass_classification/train.py
python examples/regression/train.py
```

The default is `--training-mode sklearn`. These commands download public CSV data but make **no model/API requests**. No Kaggle account or Hugging Face token is needed. This verifies the data pipeline before involving an agent.

## Data downloads and offline use

Each folder's `train.py` contains its own pinned Hugging Face revision and SHA-256 checksum in a `DATASET` constant. The Python code uses the [official Hugging Face Hub downloader](https://huggingface.co/docs/huggingface_hub/guides/download), `huggingface_hub.hf_hub_download`, to retrieve each pinned CSV into the external Hugging Face Hub cache (normally `~/.cache/huggingface/hub`). Files are checked against a 5 MB limit and their SHA-256 checksum before parsing. No dataset files are stored in the repository. Only CSV files are read; dataset-provided Python is never loaded. Raw datasets are not bundled with aklearn's MIT-licensed source code. Dataset-card license labels and source links are documented in each example.

After one download, use `--offline` (`local_files_only=True`) to require the Hub cache without network access. `--cache-dir PATH` selects another external Hub cache directory; paths inside this repository are rejected. Hugging Face environment settings such as `HF_HOME`/`HF_HUB_CACHE` are supported, provided the resolved cache is outside the repository. A checksum mismatch is an error; remove the corrupt cache file and retry online. You can also download the pinned URL from that script's `DATASET` constant manually and use `--csv PATH --offline`. Local CSV overrides must match the example's column/target schema; their actual checksum is recorded but they are not claimed to match the pinned dataset.

## Copy and run one example independently

Each folder's `train.py` is self-contained. It includes its dataset constants, downloader, preprocessing, training, metrics, argument parser and JSON reporting. It imports only standard/installed libraries (`aklearn`, sklearn, NumPy, Hugging Face); no sibling files or shared example utilities are required.

Install the dependencies from the repository once, then copy any one `train.py` to your own folder and run:

```bash
python train.py
python train.py --download-only
python train.py --offline
```

Use `--download-only` to download/verify that example's dataset without training. From the repository root:

```bash
python examples/binary_classification/train.py --download-only
python examples/multiclass_classification/train.py --download-only
python examples/regression/train.py --download-only
```

Data stay in the external Hugging Face cache; the scripts do not copy datasets into the repository. A local `--csv` override is read in place too. The example folders intentionally duplicate their loading/training logic so each can be copied without dependencies on the others.

## Training modes

| Mode | Behavior |
| --- | --- |
| `sklearn` | Ordinary gradient-based sklearn MLP training; no agent calls |
| `hybrid` | Train with sklearn, then validate agent-proposed weight edits |
| `agent_only` | Initialize weights and let the agent propose edits; no gradient training of the candidate |

Install `python -m pip install -e '.[examples,claude]'` and configure SDK authentication (for example `ANTHROPIC_API_KEY`) before choosing an agent mode. These modes make model requests and may incur charges. `--model NAME` selects an available SDK model; otherwise the SDK default is used.

`--share-training-examples --max-training-examples 16` explicitly shares a capped training sample with the agent. Without that flag, it receives weights/architecture/task/feedback but no example rows. Do not expect an arbitrary dataset's relationship to be discoverable without examples. Even with examples, agent performance is experimental and improvement is not guaranteed.

`--agent tools` switches from full JSON weight proposals to `ClaudeToolAgent`. Mathematical Python additionally requires `--enable-python`, a running Docker daemon and the image built by:

```bash
docker build -t aklearn-math:local docker/math
```

Without `--enable-python`, the other scoped tools still work; no Docker runtime is needed for tensor reads, neuron edits, forward passes or rollback.

## Evaluation protocol

- Seed 42 by default; approximately 60% training, 20% validation, 20% test. Classification splits are stratified.
- Imputers, feature scaling, categorical encoding and regression target scaling are fitted on training rows only.
- Agent prompts describe the transformed feature order. Shared examples contain transformed training inputs and original class labels, or standardized regression targets.
- Validation controls proposal acceptance. Test inputs and targets are not attached to the agent request or its tool session.
- The test split is evaluated after fitting; it is not used to select edits. Repeated proposals can still overfit the validation split.
- Every report includes a dummy predictor. `--compare-baseline` additionally trains a separate sklearn MLP on the same training rows, with the same architecture, seed, solver and iteration limit. In `agent_only`, this optional reference model uses gradient training separately; the candidate still has zero gradient iterations. Leave the flag off for a run with no gradient-trained MLP at all.

These are runnable demonstrations, not proof of superiority over sklearn. For research, repeat across seeds, avoid tuning against test metrics, compare computational/API budgets, and keep an additional untouched evaluation set when iterating on experiment design. The published examples have been verified in sklearn mode and with mocked/offline agents; no real-LLM accuracy gain is claimed.

## Reports and options

Use `--output artifacts/run.json` to save the JSON report printed to the terminal. It records dataset revision/checksum, split sizes, preprocessing counts, configuration, library versions, proposal history, test metrics and dummy/reference metrics. Reports do not contain dataset rows or provider credentials. The `artifacts/` directory is ignored by Git.

```bash
python examples/binary_classification/train.py --help
```

Each script independently supports these controls: `--hidden-units` (default 4), `--solver` (default lbfgs), `--max-iter` (500 gradient iterations), `--max-trials` (2 agent proposals), `--seed`, `--max-training-examples`, `--csv`, `--cache-dir`, `--offline`, `--output` and `--compare-baseline`.

For the implementation, open the `train.py` in the example you want to copy. The small [linear recovery](linear_recovery.py) and [tool programming](tool_programming.py) examples remain available as deterministic interface demonstrations.

## Query training batches and failures

With `--agent tools`, add `--allow-training-data-tools` to opt into
`next_training_batch`, `query_training_data`, and `inspect_training_errors`.
These tools operate on the complete training partition in bounded pages; they
never receive validation/test rows. The initial `--max-training-examples` sample
limit does not restrict this separate opt-in. See the root README for filters,
error ranking, model-space units and tool-budget behavior.

## Optional experiment tracking

All dataset scripts and `examples/refine_checkpoint.py` accept
`--tracking none|wandb|tensorboard|both` (default `none`). Install the relevant
`aklearn[wandb]`, `aklearn[tensorboard]` or combined `aklearn[tracking]` extra.
Use `--wandb-mode offline` for local W&B runs, `--tracking-dir` for log storage,
and `--wandb-project`, `--wandb-entity`, `--run-name` for W&B preferences.
View local events with `tensorboard --logdir artifacts/tracking --port 6006`.
Tracking sends aggregate metrics, not saved datasets/model bundles or raw agent
messages. See the root README for the Python context API and backend behavior.
