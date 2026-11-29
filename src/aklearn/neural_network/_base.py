"""Shared optional agent refinement for sklearn-compatible MLP subclasses."""

from copy import deepcopy
from numbers import Integral, Real

import numpy as np
from sklearn.base import is_classifier
from sklearn.metrics import check_scoring
from sklearn.model_selection import train_test_split
from sklearn.utils import _safe_indexing, check_random_state
from sklearn.utils.multiclass import type_of_target
from sklearn.utils.validation import check_consistent_length, check_is_fitted

from .._examples import sample_training_examples
from ..agents import TrialResult, WeightRequest
from ..progress import log, stage
from ..tracking import track_trial, tracked_training
from ..training_data import TrainingData
from ..weights import WeightSnapshot


class AgentRefinementMixin:
    @tracked_training
    def fit(self, X, y, sample_weight=None, *, X_val=None, y_val=None):
        """Select sklearn, hybrid, or agent-only training with validation-gated edits.

        X_val/y_val are optional, already-preprocessed holdout data. With no agent,
        this delegates training and all ordinary sklearn parameters to sklearn.
        """
        if (
            not isinstance(self.max_trials, Integral)
            or isinstance(self.max_trials, bool)
            or self.max_trials < 0
        ):
            raise ValueError("max_trials must be a non-negative integer.")
        if (
            not isinstance(self.agent_validation_fraction, Real)
            or not 0 < self.agent_validation_fraction < 1
        ):
            raise ValueError("agent_validation_fraction must be between 0 and 1.")
        if (
            not isinstance(self.min_improvement, Real)
            or not np.isfinite(self.min_improvement)
            or self.min_improvement < 0
        ):
            raise ValueError("min_improvement must be finite and non-negative.")
        if self.on_agent_error not in {"raise", "skip"}:
            raise ValueError("on_agent_error must be 'raise' or 'skip'.")
        if not isinstance(self.share_training_examples, bool):
            raise TypeError("share_training_examples must be a boolean.")
        if (
            not isinstance(self.max_training_examples, Integral)
            or isinstance(self.max_training_examples, bool)
            or self.max_training_examples < 1
        ):
            raise ValueError("max_training_examples must be a positive integer.")
        if (X_val is None) != (y_val is None):
            raise ValueError("Provide both X_val and y_val, or neither.")
        if self.training_mode not in {"auto", "sklearn", "hybrid", "agent_only"}:
            raise ValueError("training_mode must be 'auto', 'sklearn', 'hybrid', or 'agent_only'.")
        mode = self.training_mode
        if mode == "auto":
            mode = "hybrid" if self.agent is not None else "sklearn"
        if mode in {"hybrid", "agent_only"} and self.agent is None:
            raise ValueError(f"training_mode={mode!r} requires an agent.")
        if mode == "agent_only" and self.max_trials == 0:
            raise ValueError("agent_only requires max_trials > 0.")
        if mode == "agent_only" and sample_weight is not None:
            raise ValueError(
                "sample_weight is not supported in agent_only mode; use a custom scorer for weighted evaluation."
            )
        if mode == "agent_only" and self.early_stopping:
            raise ValueError(
                "early_stopping applies to sklearn training; disable it for agent_only."
            )
        optimize = mode != "sklearn" and self.max_trials > 0
        if optimize and not callable(getattr(self.agent, "propose", None)):
            raise TypeError("agent must implement propose(request).")
        if self.warm_start and (
            optimize
            or getattr(self, "agent_weights_edited_", False)
            or getattr(self, "training_mode_", None) == "agent_only"
        ):
            raise ValueError(
                "Agent refinement requires warm_start=False; optimizer state is not weight-edit aware."
            )
        classifier = is_classifier(self)
        if optimize and classifier and type_of_target(y) not in {"binary", "multiclass"}:
            raise ValueError(
                "Agent refinement supports binary/multiclass targets; use agent=None for multilabel."
            )
        X_train, y_train, training_weight = X, y, sample_weight
        check_consistent_length(X, y, sample_weight)
        if X_val is not None:
            check_consistent_length(X_val, y_val)
        elif optimize:
            indices = np.arange(len(y))
            train, val = train_test_split(
                indices,
                test_size=self.agent_validation_fraction,
                random_state=self.random_state,
                stratify=y if classifier else None,
            )
            X_train, X_val = _safe_indexing(X, train), _safe_indexing(X, val)
            y_train, y_val = _safe_indexing(y, train), _safe_indexing(y, val)
            if sample_weight is not None:
                training_weight = _safe_indexing(sample_weight, train)
        if classifier and X_val is not None and not np.isin(y_val, np.unique(y_train)).all():
            raise ValueError("Validation labels must be present in training data.")
        progress = getattr(self.agent, "verbose", self.verbose)
        with stage(
            f"Initialize MLP ({mode})" if mode == "agent_only" else f"Train MLP ({mode})",
            enabled=progress,
        ):
            if mode == "agent_only":
                self._initialize_without_training(X_train, y_train)
            else:
                super().fit(X_train, y_train, sample_weight=training_weight)
        self.training_mode_ = mode
        self.history_ = []
        self.baseline_score_ = self.best_score_ = None
        self.n_training_samples_ = X_train.shape[0] if hasattr(X_train, "shape") else len(X_train)
        self.n_validation_samples_ = (
            0 if X_val is None else (X_val.shape[0] if hasattr(X_val, "shape") else len(X_val))
        )
        self.agent_weights_edited_ = False
        if X_val is None:
            return self
        scorer = check_scoring(self, scoring=self.scoring)
        self.best_score_ = self.baseline_score_ = float(scorer(self, X_val, y_val))
        if not np.isfinite(self.best_score_):
            raise ValueError("Baseline validation score must be finite.")
        log(f"Initial validation score: {self.best_score_:.6g}", enabled=progress)
        self.history_.append(TrialResult(0, self.best_score_, True))
        track_trial(0, self.best_score_, True, self.best_score_)
        if not optimize:
            return self
        examples = None
        if self.share_training_examples:
            examples = sample_training_examples(
                X_train,
                y_train,
                limit=self.max_training_examples,
                random_state=self.random_state,
            )
        training_data = (
            TrainingData(X_train, y_train)
            if getattr(self.agent, "allow_training_data_tools", False)
            else None
        )
        for trial in range(1, self.max_trials + 1):
            request = WeightRequest(
                weights=self.get_weights(),
                task=self.task,
                trial=trial,
                history=tuple(self.history_),
                training_examples=deepcopy(examples),
                training_data=training_data,
                architecture={
                    "kind": "classifier" if classifier else "regressor",
                    "training_mode": mode,
                    "activation": self.activation,
                    "out_activation": self.out_activation_,
                    "layers": [self.coefs_[0].shape[0]] + [w.shape[1] for w in self.coefs_],
                    "classes": [str(c) for c in self.classes_] if classifier else None,
                    "scoring": self.scoring
                    if isinstance(self.scoring, str)
                    else "custom"
                    if self.scoring is not None
                    else "accuracy"
                    if classifier
                    else "r2",
                },
            )
            try:
                proposal = self.agent.propose(request)
                if not isinstance(proposal, WeightSnapshot):
                    raise TypeError("Agent must return WeightSnapshot.")
                candidate = deepcopy(self)
                proposal.apply_to(candidate)
                score = float(scorer(candidate, X_val, y_val))
                if not np.isfinite(score):
                    raise ValueError("Candidate validation score must be finite.")
                accepted = score > self.best_score_ + self.min_improvement
                log(
                    f"Trial {trial}/{self.max_trials}: score={score:.6g}; "
                    f"{'accepted' if accepted else 'rejected'}",
                    enabled=progress,
                )
                self.history_.append(TrialResult(trial, score, accepted))
                if accepted:
                    WeightSnapshot.from_estimator(candidate).apply_to(self)
                    self.best_score_ = score
                    self.agent_weights_edited_ = True
                track_trial(trial, score, accepted, self.best_score_)
            except Exception as error:
                log(f"Trial {trial} failed: {type(error).__name__}", enabled=progress)
                self.history_.append(TrialResult(trial, None, False, type(error).__name__))
                track_trial(trial, None, False, self.best_score_, error=True)
                if self.on_agent_error == "raise":
                    raise
        return self

    def _initialize_without_training(self, X, y):
        """Use sklearn's initialization only: never call fit, partial_fit or a solver.

        sklearn exposes no public initialize-only method. These three private hooks
        are intentionally isolated here and tested against the supported 1.7–1.9 range.
        """
        self._validate_params()
        hidden = self.hidden_layer_sizes
        hidden = [hidden] if isinstance(hidden, Integral) else list(hidden)
        if any(not isinstance(size, Integral) or size <= 0 for size in hidden):
            raise ValueError("hidden_layer_sizes must contain positive integers.")
        X, encoded_y = self._validate_input(X, y, incremental=False, reset=True)
        if encoded_y.ndim == 1:
            encoded_y = encoded_y.reshape(-1, 1)
        if getattr(self, "loss", None) == "poisson" and np.any(encoded_y < 0):
            raise ValueError("Poisson regression requires non-negative targets.")
        for attribute in (
            "loss_curve_",
            "validation_scores_",
            "best_loss_",
            "best_validation_score_",
        ):
            if hasattr(self, attribute):
                delattr(self, attribute)
        self._random_state = check_random_state(self.random_state)
        self._initialize(encoded_y, [X.shape[1], *hidden, encoded_y.shape[1]], X.dtype)
        self.loss_ = None  # No gradient-training loss has been computed.
        if hasattr(self, "_optimizer"):
            del self._optimizer

    def get_weights(self):
        check_is_fitted(self, "coefs_")
        return WeightSnapshot.from_estimator(self)

    def _check_incremental_edit(self):
        if (
            self.training_mode == "agent_only"
            or getattr(self, "training_mode_", None) == "agent_only"
        ):
            raise ValueError(
                "partial_fit runs gradient training and is disabled in agent_only mode; use fit for agent proposals."
            )
        if getattr(self, "agent_weights_edited_", False):
            raise ValueError(
                "partial_fit cannot resume optimizer state after agent weight edits; call fit with warm_start=False."
            )
