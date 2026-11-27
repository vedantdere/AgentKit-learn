import numpy as np
import pytest
from sklearn.base import clone, is_classifier, is_regressor
from sklearn.datasets import load_iris
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import cross_val_score
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from aklearn import AgentMLPClassifier, AgentMLPRegressor, WeightSnapshot

pytestmark = pytest.mark.filterwarnings(
    "ignore:Stochastic Optimizer:sklearn.exceptions.ConvergenceWarning"
)


class LinearAgent:
    def propose(self, request):
        good = request.trial == 1
        return WeightSnapshot((np.array([[2.0 if good else 0.0]]),), (np.array([1.0]),))


def regressor(**kwargs):
    return AgentMLPRegressor(
        estimator=MLPRegressor(hidden_layer_sizes=(), solver="sgd", max_iter=1, random_state=0),
        **kwargs,
    )


def data():
    X = np.linspace(-2, 2, 40).reshape(-1, 1)
    return X, 2 * X[:, 0] + 1


def test_accept_improvement_reject_regression_and_preserve_original():
    X, y = data()
    model = regressor(agent=LinearAgent(), max_trials=2).fit(
        X[:25], y[:25], X_val=X[25:], y_val=y[25:]
    )
    assert model.best_score_ == pytest.approx(1)
    assert model.baseline_score_ < model.best_score_
    assert [t.accepted for t in model.history_] == [True, True, False]
    np.testing.assert_allclose(model.predict(X), y)
    assert not hasattr(model.estimator, "coefs_")
    assert is_regressor(model)


def test_offline_full_training_and_clone():
    X, y = data()
    model = regressor().fit(X, y)
    assert model.n_training_samples_ == 40
    assert model.n_validation_samples_ == 0
    assert model.history_ == []
    assert clone(model).get_params()["estimator__max_iter"] == 1
    clone(model).set_params(estimator__max_iter=2)
    with pytest.raises(NotFittedError):
        regressor().predict(X)


@pytest.mark.parametrize(
    "bad",
    [
        WeightSnapshot((np.ones((2, 1)),), (np.ones(1),)),
        WeightSnapshot((np.ones((1, 1)),), (np.array([np.nan]),)),
        WeightSnapshot((), ()),
        WeightSnapshot((np.array([[1j]]),), (np.ones(1),)),
    ],
)
def test_atomic_proposal_validation(bad):
    X, y = data()
    model = regressor().fit(X, y)
    before = model.predict(X)
    with pytest.raises(ValueError):
        bad.apply_to(model.estimator_)
    np.testing.assert_array_equal(model.predict(X), before)


def test_snapshot_copy_and_roundtrip():
    X, y = data()
    model = regressor().fit(X, y)
    snapshot = model.get_weights()
    reconstructed = WeightSnapshot.from_dict(snapshot.to_dict())
    assert reconstructed.parameter_count == 2
    snapshot.coefs[0][:] = 999
    assert model.get_weights().coefs[0][0, 0] != 999
    reconstructed.apply_to(model.estimator_)


def test_invalid_agent_skip_and_raise():
    class Invalid:
        def propose(self, request):
            request.weights.coefs[0][:] = 999
            raise RuntimeError("private provider information")

    X, y = data()
    model = regressor(agent=Invalid(), max_trials=2, on_agent_error="skip").fit(X, y)
    assert len(model.history_) == 3
    assert model.history_[1].error == "RuntimeError"
    assert model.get_weights().coefs[0][0, 0] != 999
    with pytest.raises(RuntimeError):
        regressor(agent=Invalid()).fit(X, y)


def test_classifier_pipeline_cross_validation():
    X, y = load_iris(return_X_y=True)
    model = make_pipeline(
        StandardScaler(),
        AgentMLPClassifier(
            estimator=MLPClassifier(hidden_layer_sizes=(4,), max_iter=5, random_state=0)
        ),
    )
    assert np.isfinite(cross_val_score(model, X, y, cv=3)).all()
    model.fit(X, y)
    assert is_classifier(model[-1])
    np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1)
    np.testing.assert_array_equal(model[-1].classes_, [0, 1, 2])


def test_holdout_and_validation_checks():
    X, y = data()
    model = regressor(agent=LinearAgent(), max_trials=1).fit(X, y)
    assert model.n_validation_samples_ == 8
    with pytest.raises(ValueError, match="both"):
        regressor().fit(X, y, X_val=X)
    with pytest.raises(ValueError):
        regressor(max_trials=-1).fit(X, y)
    with pytest.raises(ValueError):
        regressor().fit(X, y, X_val=np.ones((4, 2)), y_val=np.ones(4))


def test_classifier_agent_receives_architecture_and_budget():
    class Identity:
        calls = 0

        def propose(self, request):
            self.calls += 1
            assert request.architecture["classes"] == ["0", "1", "2"]
            assert request.architecture["out_activation"] == "softmax"
            return request.weights

    X, y = load_iris(return_X_y=True)
    agent = Identity()
    model = AgentMLPClassifier(
        agent=agent,
        max_trials=2,
        estimator=MLPClassifier(hidden_layer_sizes=(3,), max_iter=2, random_state=0),
    ).fit(X, y)
    assert agent.calls == 2
    assert not any(t.accepted for t in model.history_[1:])
