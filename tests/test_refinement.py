"""Public weight refinement supports native sklearn without retraining or mutation."""

import json

import numpy as np
import pytest
from sklearn.neural_network import MLPClassifier, MLPRegressor

from aklearn import RefinementResult, WeightSnapshot, refine_checkpoint, refine_weights


@pytest.mark.parametrize("kind", ["binary", "multiclass", "regression"])
def test_native_sklearn_refinement_accepts_improvement_without_fit(kind, monkeypatch):
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0, 0, 1, 1]) if kind == "binary" else np.array([0, 1, 1, 2])
    if kind == "regression":
        y = X[:, 0] * 2
        cls = MLPRegressor
        scoring = "neg_mean_squared_error"
    else:
        cls = MLPClassifier
        scoring = "neg_log_loss"
    model = cls(hidden_layer_sizes=(), solver="lbfgs", random_state=0).fit(X, y)
    good = WeightSnapshot.from_estimator(model)
    initial = WeightSnapshot(
        tuple(np.zeros_like(w) for w in model.coefs_),
        tuple(np.zeros_like(b) for b in model.intercepts_),
    )
    original_prediction = model.predict(X).copy()
    requests = []

    class Agent:
        verbose = False

        def propose(self, request):
            requests.append(request)
            return good

    def no_fit(*args, **kwargs):
        raise AssertionError("must not call fit")

    monkeypatch.setattr(cls, "fit", no_fit)
    result = refine_weights(
        model,
        weights=initial.to_dict(),
        agent=Agent(),
        X_val=X,
        y_val=y,
        scoring=scoring,
        max_trials=2,
    )
    assert isinstance(result, RefinementResult)
    assert result.best_score > result.baseline_score
    assert result.history[1].accepted is True
    assert result.history[2].accepted is False
    assert result.additional_gradient_iterations == 0
    assert requests[0].training_examples is None
    np.testing.assert_array_equal(requests[0].weights.coefs[0], initial.coefs[0])
    np.testing.assert_array_equal(model.predict(X), original_prediction)
    assert result.model is not model
    assert callable(refine_checkpoint)


@pytest.mark.parametrize("format", ["json", "npz", "snapshot"])
def test_weight_formats_and_training_data_opt_in(format, tmp_path):
    X = np.array([[-2.0], [-1.0], [1.0], [2.0]])
    y = np.array([0, 0, 1, 1])
    model = MLPClassifier(hidden_layer_sizes=(), solver="lbfgs", random_state=0).fit(X, y)
    weights = WeightSnapshot.from_estimator(model)
    if format == "json":
        file = tmp_path / "weights.json"
        file.write_text(json.dumps(weights.to_dict()))
        weights = file
    elif format == "npz":
        file = tmp_path / "weights.npz"
        np.savez(file, coefs_0=weights.coefs[0], intercepts_0=weights.intercepts[0])
        weights = file
    requests = []

    class Agent:
        verbose = False

        def propose(self, request):
            requests.append(request)
            return request.weights

    refine_weights(
        model,
        agent=Agent(),
        weights=weights,
        X_val=X[:2],
        y_val=y[:2],
        X_train=X[2:],
        y_train=y[2:],
        share_training_examples=True,
        max_training_examples=1,
        max_trials=1,
    )
    assert len(requests[0].training_examples["X"]) == 1
    assert requests[0].training_examples["X"][0] in [[1.0], [2.0]]


def test_invalid_weights_and_missing_training_rows_fail_before_agent():
    X = np.array([[-1.0], [1.0]])
    model = MLPClassifier(hidden_layer_sizes=(), solver="lbfgs").fit(X, [0, 1])

    class Agent:
        verbose = False

        def propose(self, request):
            raise AssertionError("must not query")

    with pytest.raises(ValueError, match="shape"):
        refine_weights(
            model,
            agent=Agent(),
            X_val=X,
            y_val=[0, 1],
            weights={"coefs": [[[1.0], [2.0]]], "intercepts": [[0.0]]},
        )
    with pytest.raises(ValueError, match="X_train"):
        refine_weights(model, agent=Agent(), X_val=X, y_val=[0, 1], share_training_examples=True)
    with pytest.raises(ValueError, match="max_trials"):
        refine_weights(model, agent=Agent(), X_val=X, y_val=[0, 1], max_trials=0)
