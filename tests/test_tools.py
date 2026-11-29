import json
from dataclasses import replace
from io import BytesIO

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.neural_network import MLPClassifier, MLPRegressor

from aklearn import WeightRequest, WeightSnapshot, WeightToolSession
from aklearn.tools import TOOL_SCHEMAS

pytestmark = pytest.mark.filterwarnings(
    "ignore:Stochastic Optimizer:sklearn.exceptions.ConvergenceWarning"
)


def request():
    return WeightRequest(
        weights=WeightSnapshot(
            (np.array([[1.0, 2.0], [3.0, 4.0]]), np.array([[1.0], [2.0]])),
            (np.zeros(2), np.zeros(1)),
        ),
        task="test",
        architecture={"kind": "regressor", "activation": "relu", "out_activation": "identity"},
        trial=1,
        history=(),
        training_examples={"X": [[1.0, 2.0]], "y": [25.0]},
    )


def test_architecture_reads_are_copies_and_bounded():
    req = request()
    session = WeightToolSession(req, max_read_values=2)
    assert set(TOOL_SCHEMAS) == {
        "get_architecture",
        "read_weights",
        "write_weights",
        "edit_neuron",
        "inspect_activations",
        "run_forward",
        "execute_python",
        "compare_checkpoints",
        "rollback",
        "export_model",
        "next_training_batch",
        "query_training_data",
        "inspect_training_errors",
    }
    info = session.call("get_architecture")
    assert info["weight_shapes"] == [[2, 2], [2, 1]]
    assert info["shared_training_rows"] == 1
    view = session.call("read_weights", layer=0, row_count=1)
    view["values"][0][0] = 999
    assert session.snapshot().coefs[0][0, 0] == req.weights.coefs[0][0, 0] == 1
    with pytest.raises(ValueError, match="smaller"):
        session.call("read_weights", layer=0)
    assert session.call("read_weights", layer=0, tensor="intercepts")["values"] == [0.0, 0.0]


def test_atomic_edit_neuron_and_rollback():
    req = request()
    session = WeightToolSession(req)
    session.call("edit_neuron", layer=0, neuron=1, incoming=[5.0, 6.0], bias=7.0, outgoing=[8.0])
    np.testing.assert_array_equal(session.snapshot().coefs[0], [[1, 5], [3, 6]])
    np.testing.assert_array_equal(session.snapshot().coefs[1], [[1], [8]])
    assert session.snapshot().intercepts[0][1] == 7
    assert req.weights.intercepts[0][1] == 0
    changes = session.call("compare_checkpoints")
    assert sum(layer["changed"] for layer in changes["layers"]) == 4
    with pytest.raises(ValueError):
        session.call("edit_neuron", layer=0, neuron=1, bias=10, outgoing=[1, 2])
    assert session.snapshot().intercepts[0][1] == 7  # Bad edit is entirely rejected.
    session.call("rollback")
    np.testing.assert_array_equal(session.snapshot().coefs[0], req.weights.coefs[0])
    session.call("rollback", checkpoint="edit-1")
    assert session.snapshot().coefs[0][0, 1] == 5


def test_checkpoint_retention_and_invalid_tensor_rejection():
    session = WeightToolSession(request(), max_checkpoints=2)
    session.call("write_weights", layer=1, values=[[3.0], [4.0]])
    session.call("write_weights", layer=1, values=[[5.0], [6.0]])
    with pytest.raises(ValueError, match="expired"):
        session.call("rollback", checkpoint="edit-1")
    session.call("rollback", checkpoint="initial")
    for bad in ([[1.0]], [[np.nan], [2.0]], [[1j], [2.0]]):
        with pytest.raises(ValueError):
            session.call("write_weights", layer=1, values=bad)
    np.testing.assert_array_equal(session.snapshot().coefs[1], [[1], [2]])
    with pytest.raises(ValueError):
        session.call("read_weights", layer=-1)


def test_forward_activations_and_budgets():
    session = WeightToolSession(request(), max_forward_calls=2)
    assert session.call("run_forward")["predictions"] == [27.0]
    inspection = session.call("inspect_activations", layer=0, neurons=[1])
    assert inspection["values"] == [[10.0]]
    assert inspection["mean"] == [10.0]
    with pytest.raises(ValueError, match="budget"):
        session.call("run_forward")
    session = WeightToolSession(replace(request(), training_examples=None))
    with pytest.raises(ValueError, match="Provide X"):
        session.call("run_forward")
    assert session.call("run_forward", X=[[0, 0]])["predictions"] == [0.0]
    with pytest.raises(ValueError):
        session.call("run_forward", X=[[0]])
    with pytest.raises(ValueError):
        session.call("run_forward", X=[[float("inf"), 0]])
    with pytest.raises(ValueError):
        session.call("run_forward", X=[[0, 0]] * 129)
    session = WeightToolSession(request(), max_tool_calls=1)
    session.call("get_architecture")
    with pytest.raises(ValueError, match="budget"):
        session.call("get_architecture")


@pytest.mark.parametrize("activation", ["identity", "relu", "tanh", "logistic"])
def test_regression_forward_matches_sklearn(activation):
    X = np.array([[-1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    model = MLPRegressor(
        hidden_layer_sizes=(3,), activation=activation, random_state=0, max_iter=1
    ).fit(X, np.array([-1.0, 0.0, 1.0]))
    req = replace(
        request(),
        weights=WeightSnapshot.from_estimator(model),
        architecture={
            "kind": "regressor",
            "activation": activation,
            "out_activation": model.out_activation_,
        },
    )
    prediction = WeightToolSession(req).call("run_forward", X=X.tolist())["predictions"]
    np.testing.assert_allclose(prediction, model.predict(X))


@pytest.mark.parametrize("binary", [True, False])
def test_classifier_forward_matches_sklearn(binary):
    X, y = load_iris(return_X_y=True)
    if binary:
        y = (y == 1).astype(int)
    model = MLPClassifier(hidden_layer_sizes=(3,), random_state=0, max_iter=1).fit(X, y)
    req = replace(
        request(),
        weights=WeightSnapshot.from_estimator(model),
        architecture={
            "kind": "classifier",
            "activation": model.activation,
            "out_activation": model.out_activation_,
            "classes": [str(c) for c in model.classes_],
        },
    )
    output = WeightToolSession(req).call("run_forward", X=X[:5].tolist())
    np.testing.assert_allclose(output["probabilities"], model.predict_proba(X[:5]))
    assert output["predictions"] == [str(c) for c in model.predict(X[:5])]


def test_export_is_non_pickle_candidate_checkpoint_and_bounded():
    session = WeightToolSession(request(), max_exports=1)
    artifact = session.call("export_model")
    with np.load(BytesIO(session.exports[artifact["artifact"]]), allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["coef_0"], request().weights.coefs[0])
        assert json.loads(str(arrays["metadata"]))["validation_status"] == "unvalidated_candidate"
    with pytest.raises(ValueError, match="budget"):
        session.call("export_model")


def test_python_executor_only_commits_valid_results():
    class Executor:
        def execute(self, weights, code):
            weights.coefs[0][:] = 0
            return weights, "done"

    session = WeightToolSession(request(), python_executor=Executor())
    result = session.call("execute_python", code="coefs[0][:] = 0")
    assert result["stdout"] == "done"
    assert session.snapshot().coefs[0].sum() == 0

    class InvalidExecutor:
        def execute(self, weights, code):
            weights.coefs[0][:] = np.nan
            return weights, "bad"

    session.python_executor = InvalidExecutor()
    with pytest.raises(ValueError):
        session.call("execute_python", code="bad")
    assert session.snapshot().coefs[0].sum() == 0
    with pytest.raises(ValueError, match="disabled"):
        WeightToolSession(request()).call("execute_python", code="print(1)")
