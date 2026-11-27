"""Explicit consent, bounded sampling, and holdout isolation at the agent boundary."""

from copy import deepcopy

import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor as SklearnRegressor

from aklearn import AgentMLPRegressor, WeightSnapshot
from aklearn.neural_network import MLPClassifier, MLPRegressor

pytestmark = pytest.mark.filterwarnings(
    "ignore:Stochastic Optimizer:sklearn.exceptions.ConvergenceWarning"
)


class CaptureAgent:
    def __init__(self):
        self.examples = []

    def propose(self, request):
        self.examples.append(deepcopy(request.training_examples))
        return request.weights


def data():
    X = np.arange(40, dtype=float).reshape(-1, 1)
    return X, 2 * X[:, 0] + 1


def make_model(agent, **kwargs):
    return MLPRegressor(
        hidden_layer_sizes=(), random_state=42, agent=agent, training_mode="agent_only", **kwargs
    )


def test_disabled_by_default_and_no_sampling(monkeypatch):
    X, y = data()

    def forbidden(*args, **kwargs):
        raise AssertionError("Sampling without consent")

    monkeypatch.setattr("aklearn.neural_network._base.sample_training_examples", forbidden)
    agent = CaptureAgent()
    make_model(agent).fit(X, y)
    assert agent.examples == [None] * 3


@pytest.mark.parametrize("mode", ["agent_only", "hybrid"])
def test_internal_holdout_never_shared(mode):
    X, y = data()
    agent = CaptureAgent()
    model = MLPRegressor(
        hidden_layer_sizes=(),
        random_state=42,
        max_iter=1,
        training_mode=mode,
        agent=agent,
        share_training_examples=True,
        max_training_examples=100,
    ).fit(X, y)
    train, val = train_test_split(np.arange(40), test_size=0.2, random_state=42)
    examples = agent.examples[0]
    sampled_ids = {int(row[0]) for row in examples["X"]}
    assert sampled_ids == set(train)
    assert sampled_ids.isdisjoint(set(val))
    assert len(examples["X"]) == model.n_training_samples_ == 32
    for x, target in zip(examples["X"], examples["y"]):
        assert target == 2 * x[0] + 1
    assert all(e == examples for e in agent.examples)


def test_explicit_holdout_cap_and_repeatability():
    X, y = data()

    def run():
        agent = CaptureAgent()
        model = make_model(agent, share_training_examples=True, max_training_examples=5)
        model.fit(X[:25], y[:25], X_val=X[25:], y_val=y[25:])
        return agent.examples[0]

    examples = run()
    assert examples == run()
    assert len(examples["X"]) == 5
    assert len({row[0] for row in examples["X"]}) == 5
    assert all(row[0] < 25 for row in examples["X"])


def test_sparse_inputs_and_multioutput_targets():
    X, y = data()
    y = np.column_stack([y, -y])
    agent = CaptureAgent()
    make_model(agent, share_training_examples=True, max_training_examples=4).fit(csr_matrix(X), y)
    examples = agent.examples[0]
    assert len(examples["X"]) == len(examples["y"]) == 4
    for x, target in zip(examples["X"], examples["y"]):
        assert target == [2 * x[0] + 1, -(2 * x[0] + 1)]


def test_original_class_labels_not_encoded_targets():
    X, _ = data()
    y = np.where(X[:, 0] % 2 == 0, "even", "odd")
    agent = CaptureAgent()
    MLPClassifier(
        hidden_layer_sizes=(2,),
        random_state=42,
        agent=agent,
        training_mode="agent_only",
        share_training_examples=True,
        max_training_examples=8,
    ).fit(X, y)
    for x, target in zip(agent.examples[0]["X"], agent.examples[0]["y"]):
        assert target == ("even" if x[0] % 2 == 0 else "odd")


def test_examples_are_copied_for_each_request():
    X, y = data()
    original_X, original_y = X.copy(), y.copy()

    class MutatingAgent(CaptureAgent):
        def propose(self, request):
            weights = super().propose(request)
            request.training_examples["X"][0][0] = -999
            request.training_examples["y"][0] = -999
            return weights

    agent = MutatingAgent()
    make_model(agent, share_training_examples=True).fit(X, y)
    assert all(e == agent.examples[0] for e in agent.examples)
    np.testing.assert_array_equal(X, original_X)
    np.testing.assert_array_equal(y, original_y)


@pytest.mark.parametrize(
    "kwargs,exception",
    [
        ({"share_training_examples": "yes"}, TypeError),
        ({"max_training_examples": 0}, ValueError),
        ({"max_training_examples": -2}, ValueError),
        ({"max_training_examples": True}, ValueError),
        ({"max_training_examples": 1.5}, ValueError),
    ],
)
def test_invalid_sampling_configuration(kwargs, exception):
    X, y = data()
    with pytest.raises(exception):
        make_model(CaptureAgent(), **kwargs).fit(X, y)


def test_sklearn_mode_never_shares():
    X, y = data()
    agent = CaptureAgent()
    MLPRegressor(
        hidden_layer_sizes=(),
        max_iter=1,
        agent=agent,
        training_mode="sklearn",
        share_training_examples=True,
    ).fit(X, y)
    assert not agent.examples


def test_composition_wrapper_forwards_sampling_configuration():
    X, y = data()
    agent = CaptureAgent()
    model = AgentMLPRegressor(
        estimator=SklearnRegressor(hidden_layer_sizes=()),
        agent=agent,
        random_state=42,
        training_mode="agent_only",
        share_training_examples=True,
        max_training_examples=3,
    ).fit(X, y)
    assert len(agent.examples[0]["X"]) == 3
    assert clone(model).share_training_examples is True
    assert clone(model).max_training_examples == 3


def test_training_examples_can_drive_agent_only_weights():
    X, y = data()

    class LeastSquaresExampleAgent:
        def propose(self, request):
            # Deterministic contract test, not an LLM performance benchmark.
            examples = request.training_examples
            inputs = np.asarray(examples["X"])
            targets = np.asarray(examples["y"])
            slope, bias = np.linalg.lstsq(
                np.column_stack([inputs, np.ones(len(inputs))]), targets, rcond=None
            )[0]
            return WeightSnapshot((np.array([[slope]]),), (np.array([bias]),))

    model = make_model(
        LeastSquaresExampleAgent(), share_training_examples=True, max_training_examples=8
    ).fit(X[:25], y[:25], X_val=X[25:], y_val=y[25:])
    np.testing.assert_allclose(model.predict(X), y, atol=1e-10)
    assert model.n_iter_ == 0
    assert model.best_score_ == pytest.approx(1)
