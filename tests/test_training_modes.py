"""Mode tests must prove agent-only training never calls a gradient solver."""

from unittest.mock import patch

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.base import clone
from sklearn.neural_network import MLPClassifier as SklearnClassifier
from sklearn.neural_network import MLPRegressor as SklearnRegressor

from aklearn import AgentMLPClassifier, AgentMLPRegressor, WeightSnapshot
from aklearn.neural_network import MLPClassifier, MLPRegressor

pytestmark = pytest.mark.filterwarnings(
    "ignore:Stochastic Optimizer:sklearn.exceptions.ConvergenceWarning"
)


class LinearAgent:
    def __init__(self):
        self.requests = []

    def propose(self, request):
        self.requests.append(request)
        return WeightSnapshot((np.array([[2.0]]),), (np.array([1.0]),))


class IdentityAgent:
    def __init__(self):
        self.requests = []

    def propose(self, request):
        self.requests.append(request)
        return request.weights


def data():
    X = np.linspace(-1, 1, 40).reshape(-1, 1)
    return X, 2 * X[:, 0] + 1


@pytest.mark.parametrize("solver", ["adam", "sgd", "lbfgs"])
def test_agent_only_never_calls_fit_or_solver(solver):
    X, y = data()
    agent = LinearAgent()
    with (
        patch.object(SklearnRegressor, "fit", side_effect=AssertionError("gradient fit called")),
        patch.object(
            SklearnRegressor, "partial_fit", side_effect=AssertionError("partial fit called")
        ),
        patch.object(SklearnRegressor, "_fit_stochastic", side_effect=AssertionError("SGD called")),
        patch.object(SklearnRegressor, "_fit_lbfgs", side_effect=AssertionError("LBFGS called")),
        patch.object(SklearnRegressor, "_backprop", side_effect=AssertionError("backprop called")),
    ):
        model = MLPRegressor(
            hidden_layer_sizes=(),
            solver=solver,
            random_state=0,
            agent=agent,
            training_mode="agent_only",
            max_trials=2,
        ).fit(X[:25], y[:25], X_val=X[25:], y_val=y[25:])
    assert model.training_mode_ == "agent_only"
    assert model.n_iter_ == model.t_ == 0
    assert model.loss_ is None
    assert not hasattr(model, "_optimizer")
    np.testing.assert_allclose(model.predict(X), y)
    assert agent.requests[0].architecture["training_mode"] == "agent_only"
    assert agent.requests[0].weights.coefs[0][0, 0] != 2
    assert model.best_score_ == pytest.approx(1)
    assert [t.accepted for t in model.history_] == [True, True, False]


@pytest.mark.parametrize("multiclass", [False, True])
def test_agent_only_classification_and_sparse(multiclass):
    X = np.tile(np.array([[-1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]), (10, 1))
    y = np.tile(["a", "b", "c"] if multiclass else ["a", "b", "a"], 10)
    agent = IdentityAgent()
    with patch.object(SklearnClassifier, "fit", side_effect=AssertionError("gradient fit called")):
        model = MLPClassifier(
            hidden_layer_sizes=(3,), agent=agent, training_mode="agent_only", random_state=42
        ).fit(csr_matrix(X), y)
    assert model.predict(X).shape == y.shape
    np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1)
    assert model.out_activation_ == ("softmax" if multiclass else "logistic")
    assert len(model.classes_) == (3 if multiclass else 2)
    assert model.n_iter_ == 0
    assert not any(t.accepted for t in model.history_[1:])
    with pytest.raises(ValueError, match="agent_only"):
        model.partial_fit(X, y)


def test_sklearn_mode_ignores_agent_and_trains_all_rows():
    X, y = data()
    agent = LinearAgent()
    model = MLPRegressor(
        hidden_layer_sizes=(), max_iter=2, random_state=0, agent=agent, training_mode="sklearn"
    ).fit(X, y)
    expected = SklearnRegressor(hidden_layer_sizes=(), max_iter=2, random_state=0).fit(X, y)
    np.testing.assert_array_equal(model.predict(X), expected.predict(X))
    assert agent.requests == []
    assert model.n_training_samples_ == 40
    assert model.training_mode_ == "sklearn"


def test_explicit_hybrid_and_default_resolution():
    X, y = data()
    agent = LinearAgent()
    model = MLPRegressor(
        hidden_layer_sizes=(), max_iter=2, random_state=0, agent=agent, training_mode="hybrid"
    ).fit(X, y)
    assert model.n_iter_ > 0
    assert agent.requests[0].architecture["training_mode"] == "hybrid"
    assert MLPRegressor(max_iter=1).fit(X, y).training_mode_ == "sklearn"
    assert MLPRegressor(max_iter=1, agent=IdentityAgent()).fit(X, y).training_mode_ == "hybrid"
    assert clone(model).training_mode == "hybrid"
    clone(model).set_params(training_mode="agent_only")


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"training_mode": "invalid"}, "training_mode"),
        ({"training_mode": "agent_only"}, "requires an agent"),
        ({"training_mode": "hybrid"}, "requires an agent"),
        ({"training_mode": "agent_only", "agent": IdentityAgent(), "max_trials": 0}, "max_trials"),
        (
            {"training_mode": "agent_only", "agent": IdentityAgent(), "warm_start": True},
            "warm_start",
        ),
        (
            {"training_mode": "agent_only", "agent": IdentityAgent(), "early_stopping": True},
            "early_stopping",
        ),
        (
            {"training_mode": "agent_only", "agent": IdentityAgent(), "hidden_layer_sizes": (0,)},
            "positive",
        ),
    ],
)
def test_invalid_configuration(kwargs, match):
    X, y = data()
    with pytest.raises(ValueError, match=match):
        MLPRegressor(**kwargs).fit(X, y)


def test_weighted_agent_only_rejected_not_silently_ignored():
    X, y = data()
    with pytest.raises(ValueError, match="sample_weight"):
        MLPRegressor(training_mode="agent_only", agent=IdentityAgent()).fit(
            X, y, sample_weight=np.ones(len(y))
        )


def test_seeded_initialization_repeat_fit_and_multioutput():
    X, y = data()
    y = np.column_stack([y, -y])
    agent = IdentityAgent()
    model = MLPRegressor(
        hidden_layer_sizes=(2,), training_mode="agent_only", agent=agent, random_state=10
    ).fit(X, y)
    first = model.predict(X)
    model.fit(X, y)
    np.testing.assert_array_equal(model.predict(X), first)
    assert model.n_outputs_ == 2
    assert model.training_mode_ == "agent_only"


@pytest.mark.parametrize("classifier", [False, True])
def test_composition_wrapper_mode(classifier):
    X, y = data()
    if classifier:
        y = (y > 1).astype(int)
    cls = AgentMLPClassifier if classifier else AgentMLPRegressor
    original = SklearnClassifier if classifier else SklearnRegressor
    agent = IdentityAgent()
    model = cls(
        estimator=original(hidden_layer_sizes=(2,)), agent=agent, training_mode="agent_only"
    ).fit(X, y)
    assert model.estimator_.n_iter_ == 0
    assert model.training_mode_ == "agent_only"
    assert clone(model).training_mode == "agent_only"
    assert model.predict(X).shape == y.shape


def test_agent_only_invalid_proposals_keep_initial_weights():
    X, y = data()

    class InvalidAgent:
        def propose(self, request):
            return WeightSnapshot((np.array([[np.nan]]),), (np.array([0.0]),))

    model = MLPRegressor(
        hidden_layer_sizes=(),
        training_mode="agent_only",
        agent=InvalidAgent(),
        on_agent_error="skip",
        random_state=0,
    ).fit(X, y)
    assert model.best_score_ == model.baseline_score_
    assert not model.agent_weights_edited_
    assert all(t.error == "ValueError" for t in model.history_[1:])
    with pytest.raises(ValueError, match="agent_only"):
        model.partial_fit(X, y)
