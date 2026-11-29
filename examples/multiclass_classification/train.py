"""Standalone multiclass_classification example. Copy this file and run it with aklearn installed.

No sibling files or example utilities are required. Data stays in the external HF cache.
"""

import argparse
import csv
import hashlib
import io
import json
import platform
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aklearn import ClaudeAgent, ClaudeToolAgent, __version__
from aklearn.artifacts import ExperimentRecorder
from aklearn.neural_network import MLPClassifier
from aklearn.progress import log, stage
from aklearn.tracking import add_tracking_arguments, tracker_from_args

DATASET = {
    "dataset": "scikit-learn/iris",
    "revision": "0bda0ce801be0fa2f464ff845a9d5ceae99aad7d",
    "filename": "Iris.csv",
    "url": "https://huggingface.co/datasets/scikit-learn/iris/resolve/0bda0ce801be0fa2f464ff845a9d5ceae99aad7d/Iris.csv",
    "sha256": "600ac44f23c2e6e0ae37daac8ceb2baba4df963efa580eb31b3b576b28e34c55",
    "rows": 150,
    "license": "cc0-1.0",
}
FEATURES = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
TARGET = "Species"
LABELS = {"Iris-versicolor", "Iris-setosa", "Iris-virginica"}
PROJECT_ROOT = next(
    (
        parent
        for parent in Path(__file__).resolve().parents
        if (parent / "pyproject.toml").is_file() or (parent / ".git").exists()
    ),
    None,
)
MAX_CSV_BYTES = 5_000_000


@dataclass
class Dataset:
    X: np.ndarray
    y: np.ndarray
    feature_names: list
    source: dict
    missing_feature_values: int
    dropped_missing_targets: int


def _verify(data, spec):
    if len(data) > MAX_CSV_BYTES or hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError(
            "Dataset checksum/size mismatch. Remove the corrupt cache file and retry; do not disable verification."
        )
    return data


def dataset_file(*, cache_dir=None, csv_path=None, offline=False):
    """Download this pinned CSV to the external Hub cache, or read a local CSV in place."""
    if csv_path is not None:
        path = Path(csv_path)
        if path.stat().st_size > MAX_CSV_BYTES:
            raise ValueError("Local CSV exceeds the example's 5 MB limit.")
        return (
            path,
            {
                "dataset": "local_csv",
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            },
        )
    spec = DATASET
    try:
        from huggingface_hub import constants, hf_hub_download
        from huggingface_hub.errors import LocalEntryNotFoundError
    except ImportError:
        raise ImportError(
            "Install dataset example dependencies: python -m pip install -e '.[examples]'."
        ) from None
    cache = (
        Path(cache_dir if cache_dir is not None else constants.HF_HUB_CACHE).expanduser().resolve()
    )
    if PROJECT_ROOT is not None and cache.is_relative_to(PROJECT_ROOT):
        raise ValueError(
            "Dataset cache must be outside the repository. Use the default Hugging Face cache or an external --cache-dir."
        )
    try:
        path = Path(
            hf_hub_download(
                repo_id=spec["dataset"],
                repo_type="dataset",
                filename=spec["filename"],
                revision=spec["revision"],
                cache_dir=str(cache),
                local_files_only=offline,
                token=False,
            )
        )
    except LocalEntryNotFoundError:
        raise FileNotFoundError(
            "Dataset is not available in the Hugging Face cache. Run once online or provide --csv PATH."
        ) from None
    if path.stat().st_size > MAX_CSV_BYTES:
        raise ValueError("Downloaded dataset exceeds the example's 5 MB limit.")
    _verify(path.read_bytes(), spec)
    return (path, dict(spec))


def _number(value):
    text = str(value or "").strip()
    if text in {"", "?", "NA", "NaN", "nan"}:
        return np.nan
    result = float(text)
    if not np.isfinite(result):
        raise ValueError("CSV numeric values must be finite or explicit missing values.")
    return result


def load_dataset(**options):
    """Read only the documented features and target; exclude identifiers and extra columns."""
    path, source = dataset_file(**options)
    rows = csv.DictReader(io.StringIO(path.read_text(encoding="utf-8-sig")))
    required = set(FEATURES) | {TARGET}
    missing = required.difference(rows.fieldnames or [])
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    X, y, dropped = ([], [], 0)
    for row in rows:
        target = str(row[TARGET] or "").strip()
        if target not in LABELS:
            raise ValueError(f"Unexpected target label in {TARGET}.")
        X.append([_number(row[name]) for name in FEATURES])
        y.append(target)
    if len(y) < 15:
        raise ValueError("At least 15 labeled rows are required for this example.")
    X = np.asarray(X, dtype=float)
    return Dataset(X, np.asarray(y), list(FEATURES), source, int(np.isnan(X).sum()), dropped)


def prepare_data(data, seed):
    """Split first, then fit preprocessing on training rows only."""
    train_val, test = train_test_split(
        np.arange(len(data.y)), test_size=0.2, random_state=seed, stratify=data.y
    )
    train, val = train_test_split(
        train_val, test_size=0.25, random_state=seed, stratify=data.y[train_val]
    )
    numeric = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()
    )
    transform = numeric
    X_train = transform.fit_transform(data.X[train])
    X_val, X_test = (transform.transform(data.X[val]), transform.transform(data.X[test]))
    names = transform.get_feature_names_out(data.feature_names).tolist()
    target_scaler = None
    y_train, y_val, y_test = (data.y[train], data.y[val], data.y[test])
    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "feature_names": names,
        "target_scaler": target_scaler,
        "indices": {"train": train, "validation": val, "test": test},
        "transform": transform,
    }


def make_agent(args):
    if args.training_mode == "sklearn":
        return None
    if args.agent == "tools":
        return ClaudeToolAgent(
            model=args.model,
            enable_python=args.enable_python,
            verbose=not getattr(args, "quiet", False),
            allow_training_data_tools=getattr(args, "allow_training_data_tools", False),
        )
    return ClaudeAgent(model=args.model, verbose=not getattr(args, "quiet", False))


def classification_metrics(model, X, y):
    predicted, probabilities = (model.predict(X), model.predict_proba(X))
    labels = model.classes_.tolist()
    metrics = {
        "evaluated_rows": len(y),
        "actual": np.asarray(y).tolist(),
        "predicted": np.asarray(predicted).tolist(),
        "probabilities": np.asarray(probabilities).tolist(),
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "macro_f1": float(f1_score(y, predicted, average="macro", zero_division=0)),
        "log_loss": float(log_loss(y, probabilities, labels=labels)),
        "class_order": labels,
        "confusion_matrix": confusion_matrix(y, predicted, labels=labels).tolist(),
        "classification_report": classification_report(
            y, predicted, labels=labels, output_dict=True, zero_division=0
        ),
    }
    return metrics


def run_experiment(args):
    """Fit the selected training mode; inspect the held-out test set only after fitting."""
    verbose = not getattr(args, "quiet", False)
    with stage("Download/load and verify dataset", enabled=verbose):
        data = load_dataset(cache_dir=args.cache_dir, csv_path=args.csv, offline=args.offline)
    with stage("Split and preprocess data", enabled=verbose):
        prepared = prepare_data(data, args.seed)
    log(f"Dataset ready: {len(data.y)} rows; mode={args.training_mode}", enabled=verbose)
    scoring = "neg_log_loss"
    feature_note = ", ".join(prepared["feature_names"])
    target_note = "iris species"
    task_text = (
        f"Predict {target_note}. Input coordinates, in order: {feature_note}. "
        "Numerical features are median-imputed and standardized using training data only. "
        "Use supplied training examples if available. Preserve input order and class ordering."
    )
    parameters = {
        "hidden_layer_sizes": (args.hidden_units,),
        "solver": args.solver,
        "max_iter": args.max_iter,
        "random_state": args.seed,
        "training_mode": args.training_mode,
        "agent": make_agent(args),
        "share_training_examples": args.share_training_examples,
        "max_training_examples": args.max_training_examples,
        "max_trials": args.max_trials,
        "scoring": scoring,
        "task": task_text,
    }
    original_agent = parameters["agent"]
    recorder = ExperimentRecorder(
        getattr(args, "artifact_dir", None) or Path("artifacts/multiclass_classification/runs"),
        configuration=vars(args),
        dataset=data.source,
        source_file=__file__,
    )
    parameters["agent"] = recorder.wrap_agent(original_agent)
    try:
        recorder.save_data(data, prepared)
        baseline = None
        model = MLPClassifier(**parameters).fit(
            prepared["X_train"],
            prepared["y_train"],
            X_val=prepared["X_val"],
            y_val=prepared["y_val"],
        )

        def evaluate(fitted):
            # Always evaluate the entire fixed test partition, never an LLM sample.
            result = classification_metrics(fitted, prepared["X_test"], prepared["y_test"])
            result["row_indices"] = prepared["indices"]["test"].tolist()
            if result["evaluated_rows"] != len(prepared["indices"]["test"]):
                raise ValueError("Evaluation must cover the complete test partition")
            return result

        dummy = DummyClassifier(strategy="prior").fit(prepared["X_train"], prepared["y_train"])
        report = {
            "task": "multiclass_classification",
            "dataset": data.source,
            "data": {
                "labeled_rows": len(data.y),
                "raw_features": len(data.feature_names),
                "transformed_features": len(prepared["feature_names"]),
                "missing_feature_values": data.missing_feature_values,
                "dropped_missing_targets": data.dropped_missing_targets,
                "split_sizes": {key: len(indices) for key, indices in prepared["indices"].items()},
            },
            "evaluation": {
                "method": "fixed_stratified_holdout",
                "seed": args.seed,
                "test_rows": len(prepared["indices"]["test"]),
                "test_fraction": 0.2,
                "development_rows": len(prepared["indices"]["train"])
                + len(prepared["indices"]["validation"]),
                "note": "Validation is internal to development data; all models use the same complete test partition. Training-example sharing does not subsample the test set.",
            },
            "configuration": {
                "training_mode": model.training_mode_,
                "seed": args.seed,
                "hidden_units": args.hidden_units,
                "solver": args.solver,
                "max_iter": args.max_iter,
                "max_trials": args.max_trials,
                "agent": None if original_agent is None else type(original_agent).__name__,
                "share_training_examples": args.share_training_examples,
                "max_training_examples": args.max_training_examples,
                "allow_training_data_tools": getattr(args, "allow_training_data_tools", False),
            },
            "validation": {
                "scoring": scoring,
                "target_space": "class probabilities",
                "initial_score": model.baseline_score_,
                "selected_score": model.best_score_,
                "trials": [asdict(trial) for trial in model.history_],
            },
            "gradient_iterations": model.n_iter_,
            "test": evaluate(model),
            "dummy_test": evaluate(dummy),
            "versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "sklearn": sklearn.__version__,
                "aklearn": __version__,
            },
        }
        if args.compare_baseline:
            baseline_parameters = {
                **parameters,
                "agent": None,
                "training_mode": "sklearn",
                "share_training_examples": False,
            }
            baseline = MLPClassifier(**baseline_parameters).fit(
                prepared["X_train"], prepared["y_train"]
            )
            report["sklearn_reference_test"] = evaluate(baseline)
        report["artifacts"] = str(recorder.path.resolve())
        with stage("Save reusable model and experiment records", enabled=verbose):
            recorder.finish(
                model, prepared, data.feature_names, report, baseline=baseline, dummy=dummy
            )
        log(f"Model bundle saved: {recorder.path}", enabled=verbose)
        return report
    except BaseException as error:
        recorder.fail(error)
        raise


def build_parser():
    parser = argparse.ArgumentParser(
        description="aklearn multiclass_classification on a pinned public Hugging Face CSV"
    )
    parser.add_argument(
        "--training-mode", choices=("sklearn", "hybrid", "agent_only"), default="sklearn"
    )
    parser.add_argument(
        "--quiet", action="store_true", help="Disable progress and SDK event summaries."
    )
    parser.add_argument("--agent", choices=("claude", "tools"), default="claude")
    parser.add_argument(
        "--model", help="Optional Claude SDK model name; otherwise use the SDK default."
    )
    parser.add_argument(
        "--enable-python",
        action="store_true",
        help="Enable Docker math runtime with --agent tools.",
    )
    parser.add_argument("--share-training-examples", action="store_true")
    parser.add_argument(
        "--allow-training-data-tools",
        action="store_true",
        help="Allow tool agent to query the entire training partition, never holdouts.",
    )
    parser.add_argument("--max-training-examples", type=int, default=16)
    parser.add_argument("--max-trials", type=int, default=2)
    parser.add_argument("--hidden-units", type=int, default=4)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--solver", choices=("lbfgs", "adam", "sgd"), default="lbfgs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="External Hugging Face cache directory; must be outside this repository.",
    )
    parser.add_argument(
        "--csv", type=Path, help="Use a local CSV with this example's documented column schema."
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use only the Hugging Face cache or --csv; never download.",
    )
    parser.add_argument(
        "--compare-baseline",
        action="store_true",
        help="Also train a separate sklearn MLP reference.",
    )
    parser.add_argument(
        "--artifact-dir", type=Path, help="Parent directory for unique complete run bundles."
    )
    parser.add_argument("--output", type=Path, help="Optional JSON metrics report path.")
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Download/verify this dataset without training.",
    )
    add_tracking_arguments(parser)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    if args.allow_training_data_tools and (
        args.agent != "tools" or args.training_mode == "sklearn"
    ):
        parser.error("--allow-training-data-tools requires --agent tools and agent training mode")
    if args.enable_python and (args.agent != "tools" or args.training_mode == "sklearn"):
        parser.error("--enable-python requires --agent tools and an agent training mode.")
    if (
        args.max_training_examples < 1
        or args.max_trials < 1
        or args.hidden_units < 1
        or (args.max_iter < 1)
    ):
        parser.error("Example limits and iteration counts must be positive.")
    if args.download_only:
        path, source = dataset_file(
            cache_dir=args.cache_dir, csv_path=args.csv, offline=args.offline
        )
        print(f"{source['dataset']}: {path} (verified SHA-256 {source['sha256']})")
        return
    with tracker_from_args(args) as tracker:
        with stage("Run experiment and evaluate held-out test data", enabled=not args.quiet):
            report = run_experiment(args)
        tracker.log_report(report)
        if tracker.path is not None:
            log(f"Tracking logs: {tracker.path}", enabled=not args.quiet)
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
        log(f"Report saved: {args.output}", enabled=not args.quiet)


if __name__ == "__main__":
    main()
