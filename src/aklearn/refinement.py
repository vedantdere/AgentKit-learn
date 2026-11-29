"""Refine an existing fitted bundle without calling fit or reinitializing weights."""

import json
from copy import copy, deepcopy
from dataclasses import asdict, dataclass
from numbers import Integral, Real
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from sklearn.base import is_classifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    check_scoring,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.utils.multiclass import type_of_target
from sklearn.utils.validation import check_consistent_length, check_is_fitted

from ._examples import sample_training_examples
from .agents import TrialResult, WeightRequest
from .artifacts import ExperimentRecorder, load_bundle
from .progress import log
from .tracking import track_trial, tracked_training
from .training_data import TrainingData
from .weights import WeightSnapshot


@dataclass(frozen=True)
class RefinementResult:
    """Selected fitted model and copied weights; validation scores are maximized."""

    model: object
    weights: WeightSnapshot
    baseline_score: float
    best_score: float
    history: tuple[TrialResult, ...]
    additional_gradient_iterations: int = 0


def _starting_weights(weights, estimator):
    if weights is None:
        return WeightSnapshot.from_estimator(estimator)
    if isinstance(weights, WeightSnapshot):
        return weights
    if isinstance(weights, dict):
        return WeightSnapshot.from_dict(weights)
    if isinstance(weights, (str, Path)):
        path = Path(weights)
        if path.suffix.lower() == ".json":
            return WeightSnapshot.from_dict(json.loads(path.read_text()))
        with np.load(path, allow_pickle=False) as archive:
            return WeightSnapshot(
                tuple(archive[f"coefs_{i}"].copy() for i in range(len(estimator.coefs_))),
                tuple(archive[f"intercepts_{i}"].copy() for i in range(len(estimator.intercepts_))),
            )
    raise TypeError(
        "weights must be a WeightSnapshot, coefs/intercepts dictionary, NPZ or JSON path"
    )


@tracked_training
def refine_weights(
    estimator,
    *,
    agent,
    X_val,
    y_val,
    weights=None,
    scoring=None,
    X_train=None,
    y_train=None,
    share_training_examples=False,
    max_training_examples=16,
    max_trials=3,
    min_improvement=0.0,
    task=None,
    random_state=42,
    on_agent_error="raise",
):
    """Refine weights on a copy of a fitted sklearn/aklearn MLP without training.

    Validation rows are used only by the host scorer. Optional shared examples
    must be supplied separately as training rows in the estimator's input/target
    space. No preprocessing is fitted here. The original estimator is unchanged.
    weights accepts a WeightSnapshot, coefs/intercepts dict, NPZ or JSON path;
    None uses the estimator's current weights. Higher validation score wins.
    """
    if not isinstance(estimator, (MLPClassifier, MLPRegressor)):
        raise TypeError("estimator must be a fitted sklearn or aklearn MLP")
    check_is_fitted(estimator, ["coefs_", "intercepts_"])
    if isinstance(max_trials, bool) or not isinstance(max_trials, Integral) or max_trials < 1:
        raise ValueError("max_trials must be a positive integer")
    if (
        isinstance(max_training_examples, bool)
        or not isinstance(max_training_examples, Integral)
        or max_training_examples < 1
    ):
        raise ValueError("max_training_examples must be a positive integer")
    if (
        not isinstance(min_improvement, Real)
        or not np.isfinite(min_improvement)
        or min_improvement < 0
    ):
        raise ValueError("min_improvement must be finite and non-negative")
    if on_agent_error not in {"raise", "skip"}:
        raise ValueError("on_agent_error must be 'raise' or 'skip'")
    if not isinstance(share_training_examples, bool):
        raise TypeError("share_training_examples must be a boolean")
    if not callable(getattr(agent, "propose", None)):
        raise TypeError("agent must implement propose(request)")
    check_consistent_length(X_val, y_val)
    classifier = is_classifier(estimator)
    if classifier and type_of_target(y_val) not in {"binary", "multiclass"}:
        raise ValueError("Only binary and multiclass classification are supported")
    if classifier and not np.isin(y_val, estimator.classes_).all():
        raise ValueError("Validation labels must match the fitted model classes")
    # Do not deepcopy live agents/clients/callbacks attached to an aklearn model.
    clean = copy(estimator)
    if hasattr(clean, "agent"):
        clean.agent = None
    selected = deepcopy(clean)
    _starting_weights(weights, estimator).apply_to(selected)
    selected.warm_start = False
    scorer = check_scoring(selected, scoring=scoring)
    initial = float(scorer(selected, X_val, y_val))
    if not np.isfinite(initial):
        raise ValueError("Initial validation score must be finite")
    selected.baseline_score_ = selected.best_score_ = initial
    selected.history_ = [TrialResult(0, initial, True)]
    track_trial(0, initial, True, initial)
    examples = None
    if share_training_examples:
        if X_train is None or y_train is None:
            raise ValueError("Provide X_train and y_train separately to share training examples")
        check_consistent_length(X_train, y_train)
        examples = sample_training_examples(
            X_train, y_train, limit=max_training_examples, random_state=random_state
        )
    training_data = None
    if getattr(agent, "allow_training_data_tools", False):
        if X_train is None or y_train is None:
            raise ValueError("Provide X_train and y_train for training-data tools")
        training_data = TrainingData(X_train, y_train)
    verbose = getattr(agent, "verbose", True)
    log(
        f"Loaded weights; initial validation score={initial:.6g}; no sklearn training",
        enabled=verbose,
    )
    for trial in range(1, max_trials + 1):
        request = WeightRequest(
            weights=WeightSnapshot.from_estimator(selected),
            task=task if task is not None else getattr(estimator, "task", ""),
            architecture={
                "kind": "classifier" if classifier else "regressor",
                "training_mode": "hybrid",
                "initialization": "supplied_weights",
                "activation": selected.activation,
                "out_activation": selected.out_activation_,
                "layers": [selected.coefs_[0].shape[0]] + [w.shape[1] for w in selected.coefs_],
                "classes": [str(c) for c in selected.classes_] if classifier else None,
                "scoring": scoring
                if isinstance(scoring, str)
                else "custom"
                if scoring is not None
                else "accuracy"
                if classifier
                else "r2",
            },
            trial=trial,
            history=tuple(selected.history_),
            training_examples=deepcopy(examples),
            training_data=training_data,
        )
        try:
            proposal = agent.propose(request)
            if not isinstance(proposal, WeightSnapshot):
                raise TypeError("Agent must return WeightSnapshot")
            candidate = deepcopy(selected)
            proposal.apply_to(candidate)
            score = float(scorer(candidate, X_val, y_val))
            if not np.isfinite(score):
                raise ValueError("Candidate validation score must be finite")
            accepted = score > selected.best_score_ + min_improvement
            selected.history_.append(TrialResult(trial, score, accepted))
            if accepted:
                WeightSnapshot.from_estimator(candidate).apply_to(selected)
                selected.best_score_ = score
                selected.agent_weights_edited_ = True
            log(
                f"Trial {trial}/{max_trials}: score={score:.6g}; "
                f"{'accepted' if accepted else 'rejected'}",
                enabled=verbose,
            )
            track_trial(trial, score, accepted, selected.best_score_)
        except Exception as error:
            selected.history_.append(TrialResult(trial, None, False, type(error).__name__))
            track_trial(trial, None, False, selected.best_score_, error=True)
            if on_agent_error == "raise":
                raise
    return RefinementResult(
        selected,
        WeightSnapshot.from_estimator(selected),
        initial,
        selected.best_score_,
        tuple(selected.history_),
    )


def refine_checkpoint(
    checkpoint,
    *,
    agent,
    trusted=False,
    weights=None,
    max_trials=3,
    share_training_examples=False,
    max_training_examples=16,
    artifact_dir=None,
    source_file=None,
    seed=42,
):
    """Load saved preprocessing/splits; validate edits against the original validation set.

    An optional NPZ can replace starting weights, but requires the fitted bundle
    for architecture, class mapping and preprocessing. Test rows are never sent to
    the agent. Repeated optimization against one validation set can overfit it.
    """
    if isinstance(max_trials, bool) or not isinstance(max_trials, int) or max_trials < 1:
        raise ValueError("max_trials must be a positive integer")
    if not callable(getattr(agent, "propose", None)):
        raise TypeError("agent must implement propose(request)")
    bundle = load_bundle(checkpoint, trusted=trusted)
    parent = Path(checkpoint).resolve()
    if parent.is_file():
        parent = parent.parent
    old = json.loads((parent / "metrics.json").read_text())
    schema = json.loads((parent / "schema.json").read_text())
    with np.load(parent / "data.npz", allow_pickle=False) as archive:
        data_arrays = {name: archive[name].copy() for name in archive.files}
    prepared = {
        k: data_arrays[k] for k in ["X_train", "X_val", "X_test", "y_train", "y_val", "y_test"]
    }
    prepared.update(
        transform=bundle.transform,
        target_scaler=bundle.target_scaler,
        feature_names=schema["transformed_features"],
        indices=schema["splits"],
    )
    data = SimpleNamespace(
        X=data_arrays["X"], y=data_arrays["y"], feature_names=schema["raw_features"]
    )
    model = bundle.model
    classifier = is_classifier(model)
    scoring = old["validation"]["scoring"]
    original_iterations = model.n_iter_
    recorder = ExperimentRecorder(
        artifact_dir or parent.parent / "refinements",
        configuration={
            "checkpoint": str(Path(checkpoint).resolve()),
            "weights": str(Path(weights).resolve())
            if isinstance(weights, (str, Path))
            else type(weights).__name__
            if weights is not None
            else None,
            "model": getattr(agent, "model", None),
            "max_trials": max_trials,
            "share_training_examples": share_training_examples,
            "max_training_examples": max_training_examples,
            "allow_training_data_tools": getattr(agent, "allow_training_data_tools", False),
            "seed": seed,
        },
        dataset=old["dataset"],
        source_file=source_file,
    )
    wrapped = recorder.wrap_agent(agent)
    try:
        recorder.save_data(data, prepared)
        result = refine_weights(
            model,
            agent=wrapped,
            weights=weights,
            X_val=prepared["X_val"],
            y_val=prepared["y_val"],
            scoring=scoring,
            X_train=prepared["X_train"],
            y_train=prepared["y_train"],
            share_training_examples=share_training_examples,
            max_training_examples=max_training_examples,
            max_trials=max_trials,
            min_improvement=getattr(model, "min_improvement", 0.0),
            random_state=seed,
        )
        model = result.model
        bundle.model = model
        # Evaluate only after selection. bundle.model is the selected model itself.
        predicted = bundle.predict(data.X[np.asarray(schema["splits"]["test"])])
        target = prepared["y_test"]
        if classifier:
            probs = bundle.predict_proba(data.X[np.asarray(schema["splits"]["test"])])
            metrics = {
                "accuracy": accuracy_score(target, predicted),
                "balanced_accuracy": balanced_accuracy_score(target, predicted),
                "macro_f1": f1_score(target, predicted, average="macro"),
                "log_loss": log_loss(target, probs, labels=model.classes_),
                "class_order": model.classes_.tolist(),
                "confusion_matrix": confusion_matrix(
                    target, predicted, labels=model.classes_
                ).tolist(),
                "classification_report": classification_report(
                    target, predicted, output_dict=True, zero_division=0
                ),
            }
            if len(model.classes_) == 2:
                metrics["roc_auc_positive_class"] = roc_auc_score(
                    target == model.classes_[1], probs[:, 1]
                )
        else:
            metrics = {
                "mae": mean_absolute_error(target, predicted),
                "rmse": float(np.sqrt(mean_squared_error(target, predicted))),
                "r2": r2_score(target, predicted),
            }
        report = {
            "task": old["task"],
            "dataset": old["dataset"],
            "data": old["data"],
            "configuration": {
                "training_mode": "checkpoint_refinement",
                "model": getattr(agent, "model", None),
            },
            "parent_checkpoint": str(Path(checkpoint).resolve()),
            "parent_test": old["test"]
            if Path(checkpoint).is_dir() or Path(checkpoint).name == "model.joblib"
            else None,
            "validation": {
                "scoring": scoring,
                "initial_score": model.baseline_score_,
                "selected_score": model.best_score_,
                "trials": [asdict(t) for t in model.history_],
            },
            "additional_gradient_iterations": 0,
            "gradient_iterations": original_iterations,
            "test": metrics,
            "artifacts": str(recorder.path.resolve()),
        }
        recorder.finish(model, prepared, schema["raw_features"], report)
        return report
    except BaseException as error:
        recorder.fail(error)
        raise
