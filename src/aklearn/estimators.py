"""Scikit-learn meta-estimators with validation-gated, gradient-free weight edits."""

from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.utils.multiclass import type_of_target
from sklearn.utils.validation import check_is_fitted, validate_data

from .neural_network import MLPClassifier as NativeClassifier
from .neural_network import MLPRegressor as NativeRegressor
from .weights import WeightSnapshot


class _AgentMLPBase(BaseEstimator):
    def __init__(
        self,
        estimator=None,
        *,
        agent=None,
        training_mode="auto",
        share_training_examples=False,
        max_training_examples=16,
        max_trials=3,
        validation_fraction=0.2,
        scoring=None,
        random_state=0,
        task="",
        min_improvement=0.0,
        on_agent_error="raise",
    ):
        self.estimator = estimator
        self.agent = agent
        self.training_mode = training_mode
        self.share_training_examples = share_training_examples
        self.max_training_examples = max_training_examples
        self.max_trials = max_trials
        self.validation_fraction = validation_fraction
        self.scoring = scoring
        self.random_state = random_state
        self.task = task
        self.min_improvement = min_improvement
        self.on_agent_error = on_agent_error

    def fit(self, X, y, *, X_val=None, y_val=None, sample_weight=None):
        if (X_val is None) != (y_val is None):
            raise ValueError("Provide both X_val and y_val, or neither.")
        classifier = self._kind == "classifier"
        X, y = validate_data(self, X, y, multi_output=not classifier, y_numeric=not classifier)
        if classifier and type_of_target(y) not in {"binary", "multiclass"}:
            raise ValueError("This wrapper supports binary and multiclass targets, not multilabel.")
        model_type = MLPClassifier if classifier else MLPRegressor
        if self.estimator is not None and not isinstance(self.estimator, model_type):
            raise TypeError(f"estimator must be a {model_type.__name__}.")
        if X_val is not None:
            X_val, y_val = validate_data(
                self,
                X_val,
                y_val,
                reset=False,
                multi_output=not classifier,
                y_numeric=not classifier,
            )
        template = (
            self.estimator
            if self.estimator is not None
            else model_type(
                hidden_layer_sizes=(16,),
                max_iter=300,
                random_state=self.random_state,
            )
        )
        parameters = template.get_params(deep=False)
        parameters.update(
            agent=self.agent,
            training_mode=self.training_mode,
            share_training_examples=self.share_training_examples,
            max_training_examples=self.max_training_examples,
            max_trials=self.max_trials,
            agent_validation_fraction=self.validation_fraction,
            scoring=self.scoring,
            task=self.task,
            min_improvement=self.min_improvement,
            on_agent_error=self.on_agent_error,
        )
        model = (NativeClassifier if classifier else NativeRegressor)(**parameters)
        model.fit(X, y, X_val=X_val, y_val=y_val, sample_weight=sample_weight)
        self.estimator_ = model
        if classifier:
            self.classes_ = model.classes_.copy()
        for attribute in (
            "history_",
            "baseline_score_",
            "best_score_",
            "n_training_samples_",
            "n_validation_samples_",
            "training_mode_",
            "agent_weights_edited_",
        ):
            setattr(self, attribute, getattr(model, attribute))
        return self

    def predict(self, X):
        check_is_fitted(self, "estimator_")
        X = validate_data(self, X, reset=False)
        return self.estimator_.predict(X)

    def get_weights(self):
        check_is_fitted(self, "estimator_")
        return WeightSnapshot.from_estimator(self.estimator_)


class AgentMLPClassifier(ClassifierMixin, _AgentMLPBase):
    """A fitted MLPClassifier followed by optional validation-gated agent edits."""

    _kind = "classifier"

    def predict_proba(self, X):
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(validate_data(self, X, reset=False))


class AgentMLPRegressor(RegressorMixin, _AgentMLPBase):
    """A fitted MLPRegressor followed by optional validation-gated agent edits."""

    _kind = "regressor"
