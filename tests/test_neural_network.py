"""Verify import-replacement compatibility against the installed sklearn version."""

import inspect

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.datasets import load_iris
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPClassifier as SklearnClassifier
from sklearn.neural_network import MLPRegressor as SklearnRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aklearn import ClaudeAgent, WeightSnapshot
from aklearn.neural_network import MLPClassifier, MLPRegressor

pytestmark = pytest.mark.filterwarnings(
    "ignore:Stochastic Optimizer:sklearn.exceptions.ConvergenceWarning"
)


@pytest.mark.parametrize(
    "replacement,original", [(MLPClassifier, SklearnClassifier), (MLPRegressor, SklearnRegressor)]
)
def test_constructor_defaults_match_sklearn(replacement, original):
    actual = inspect.signature(replacement).parameters
    for name, parameter in inspect.signature(original).parameters.items():
        assert name in actual
        assert actual[name].default == parameter.default
        assert actual[name].kind == parameter.kind
    assert inspect.signature(replacement.partial_fit) == inspect.signature(original.partial_fit)
    assert clone(replacement()).get_params()["hidden_layer_sizes"] == (100,)


@pytest.mark.parametrize(
    "replacement,original", [(MLPClassifier, SklearnClassifier), (MLPRegressor, SklearnRegressor)]
)
def test_no_agent_exact_training_parity(replacement, original):
    X, y = load_iris(return_X_y=True)
    weights = np.linspace(1, 2, len(y))
    kwargs = {"hidden_layer_sizes": (4,), "max_iter": 3, "random_state": 8}
    actual = replacement(**kwargs).fit(X, y, sample_weight=weights)
    expected = original(**kwargs).fit(X, y, sample_weight=weights)
    np.testing.assert_array_equal(actual.predict(X), expected.predict(X))
    for a, b in zip(actual.coefs_, expected.coefs_):
        np.testing.assert_array_equal(a, b)
    assert actual.n_iter_ == expected.n_iter_
    assert actual.n_features_in_ == expected.n_features_in_
    assert actual.n_training_samples_ == len(y)
    assert actual.history_ == []
    assert is_classifier(actual) if replacement is MLPClassifier else is_regressor(actual)
    if replacement is MLPClassifier:
        np.testing.assert_array_equal(actual.predict_log_proba(X), expected.predict_log_proba(X))


def test_pipeline_grid_search_and_sparse():
    X, y = load_iris(return_X_y=True)
    pipeline = make_pipeline(StandardScaler(), MLPClassifier(max_iter=2, random_state=0))
    search = GridSearchCV(pipeline, {"mlpclassifier__hidden_layer_sizes": [(3,), (4,)]}, cv=2).fit(
        X, y
    )
    assert search.predict(X).shape == y.shape
    model = MLPClassifier(hidden_layer_sizes=(3,), max_iter=2, random_state=0).fit(csr_matrix(X), y)
    assert model.predict(csr_matrix(X)).shape == y.shape


def test_incremental_and_multilabel_compatibility():
    X = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    y = np.array([[0, 1], [1, 0], [1, 1], [0, 0]])
    model = MLPClassifier(hidden_layer_sizes=(3,), random_state=0).fit(X, y)
    assert model.predict(X).shape == y.shape
    classifier = MLPClassifier(hidden_layer_sizes=(3,), random_state=0)
    classifier.partial_fit(X, y[:, 0], classes=[0, 1])
    classifier.partial_fit(X, y[:, 0])
    regressor = MLPRegressor(hidden_layer_sizes=(3,), random_state=0)
    regressor.partial_fit(X, y)
    assert regressor.predict(X).shape == y.shape
    assert not hasattr(MLPRegressor(solver="lbfgs"), "partial_fit")


class LinearAgent:
    def propose(self, request):
        return WeightSnapshot(
            (np.array([[2.0 if request.trial == 1 else 0.0]]),), (np.array([1.0]),)
        )


def test_direct_agent_refinement_and_optimizer_guard():
    X = np.linspace(-2, 2, 40).reshape(-1, 1)
    y = 2 * X[:, 0] + 1
    model = MLPRegressor(
        hidden_layer_sizes=(),
        solver="sgd",
        max_iter=1,
        random_state=0,
        agent=LinearAgent(),
        max_trials=2,
    ).fit(X[:25], y[:25], X_val=X[25:], y_val=y[25:])
    assert model.best_score_ == pytest.approx(1)
    assert model.best_score_ > model.baseline_score_
    assert [t.accepted for t in model.history_] == [True, True, False]
    np.testing.assert_allclose(model.predict(X), y)
    with pytest.raises(ValueError, match="optimizer"):
        model.partial_fit(X, y)
    with pytest.raises(ValueError, match="warm_start"):
        clone(model).set_params(warm_start=True).fit(X, y)
    assert clone(MLPRegressor(agent=ClaudeAgent(model="example"))).agent.model == "example"


def test_agent_holdout_splits_sample_weights():
    X = np.linspace(-2, 2, 40).reshape(-1, 1)
    y = 2 * X[:, 0] + 1
    model = MLPRegressor(
        hidden_layer_sizes=(),
        solver="sgd",
        max_iter=1,
        random_state=0,
        agent=LinearAgent(),
        max_trials=1,
    ).fit(X, y, sample_weight=np.ones(40))
    assert model.n_training_samples_ == 32
    assert model.n_validation_samples_ == 8
