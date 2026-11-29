"""Training queries and failure mining must not expose validation/test rows."""

from dataclasses import replace

import numpy as np
import pytest
from scipy import sparse
from test_tools import request

from aklearn import MLPRegressor, WeightRequest, WeightSnapshot, WeightToolSession, refine_weights
from aklearn.training_data import TrainingData


def session(classifier=False, sparse_inputs=False):
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = (
        np.array(["a", "b", "b", "a"], dtype=object)
        if classifier
        else np.array([0.0, 2.0, 4.0, 6.0])
    )
    req = WeightRequest(
        weights=WeightSnapshot((np.array([[0.0]]),), (np.zeros(1),)),
        task="test",
        trial=1,
        history=(),
        architecture={
            "kind": "classifier" if classifier else "regressor",
            "activation": "relu",
            "out_activation": "logistic" if classifier else "identity",
            "classes": ["a", "b"],
        },
        training_data=TrainingData(sparse.csr_matrix(X) if sparse_inputs else X, y),
    )
    return WeightToolSession(req)


def test_opt_in_required_for_each_tool():
    value = WeightToolSession(request())
    for name in ["next_training_batch", "query_training_data", "inspect_training_errors"]:
        with pytest.raises(ValueError, match="opt-in|opt|allow_training"):
            value.call(name)


@pytest.mark.parametrize("sparse_inputs", [False, True])
def test_batch_paging_reset_and_query(sparse_inputs):
    value = session(sparse_inputs=sparse_inputs)
    assert [r["row_id"] for r in value.call("next_training_batch", batch_size=2)["rows"]] == [0, 1]
    assert [r["row_id"] for r in value.call("next_training_batch", batch_size=2)["rows"]] == [2, 3]
    assert value.call("next_training_batch")["rows"] == []
    assert value.call("next_training_batch", reset=True, batch_size=1)["rows"][0]["row_id"] == 0
    result = value.call(
        "query_training_data", filters=[{"field": "feature", "feature": 0, "op": "ge", "value": 2}]
    )
    assert [r["y"] for r in result["rows"]] == [4, 6]
    result["rows"][0]["X"][0] = -100
    assert value.query_training_data(filters=[{"field": "target", "op": "eq", "value": 4}])["rows"][
        0
    ]["X"] == [2]


def test_regression_failures_rank_current_candidate_and_refresh_after_edit():
    value = session()
    result = value.call("inspect_training_errors", limit=2)
    assert [r["row_id"] for r in result["rows"]] == [3, 2]
    assert result["rows"][0]["error"] == 36
    forwards = value._forwards
    value.call("inspect_training_errors", offset=2)
    assert value._forwards == forwards
    value.call("write_weights", layer=0, values=[[2.0]])
    result = value.call("inspect_training_errors")
    assert all(r["error"] == 0 for r in result["rows"])
    assert result["checkpoint"] != "initial"
    value.call("rollback", checkpoint="initial")
    assert value.call("inspect_training_errors")["rows"][0]["error"] == 36


def test_classification_failure_filter_and_object_targets():
    value = session(classifier=True)
    result = value.call("inspect_training_errors", only_misclassified=True)
    assert {r["row_id"] for r in result["rows"]} == {1, 2}
    assert all(r["misclassified"] for r in result["rows"])
    assert (
        value.call("query_training_data", filters=[{"field": "target", "op": "eq", "value": "a"}])[
            "total_matches"
        ]
        == 2
    )


def test_budgets_and_invalid_queries():
    value = session()
    with pytest.raises(ValueError, match="budget"):
        value.call("next_training_batch", batch_size=10000)
    with pytest.raises(ValueError, match="operator"):
        value.call(
            "query_training_data", filters=[{"field": "target", "op": "eval", "value": "import os"}]
        )
    value.max_forward_calls = 0
    with pytest.raises(ValueError, match="budget"):
        value.call("inspect_training_errors")


def test_fitting_and_refinement_attach_only_training_partition():
    received = []

    class Agent:
        verbose = False
        allow_training_data_tools = True

        def propose(self, req):
            received.append(req)
            return req.weights

    X = np.arange(6.0).reshape(-1, 1)
    model = MLPRegressor(
        hidden_layer_sizes=(2,), training_mode="agent_only", agent=Agent(), max_trials=1
    )
    model.fit(X, X.ravel(), X_val=np.array([[100.0], [101.0]]), y_val=np.array([100.0, 101.0]))
    assert received[0].training_examples is None
    np.testing.assert_array_equal(received[0].training_data.X, X)
    refine_weights(
        model,
        agent=Agent(),
        X_train=X,
        y_train=X.ravel(),
        X_val=np.array([[102.0]]),
        y_val=[102.0],
        scoring="neg_mean_squared_error",
        max_trials=1,
    )
    np.testing.assert_array_equal(received[-1].training_data.X, X)
    with pytest.raises(ValueError, match="X_train"):
        refine_weights(model, agent=Agent(), X_val=X, y_val=X.ravel())
    req = replace(received[-1], training_data=None)
    assert WeightToolSession(req).get_architecture()["training_data_tools"] is False


def test_multiclass_errors_and_multioutput_regression():
    base = session(classifier=True)
    req = WeightRequest(
        weights=WeightSnapshot((np.zeros((1, 3)),), (np.zeros(3),)),
        task="test",
        trial=1,
        history=(),
        architecture={
            "kind": "classifier",
            "activation": "relu",
            "out_activation": "softmax",
            "classes": ["a", "b", "c"],
        },
        training_data=TrainingData(np.array([[0.0], [1.0], [2.0]]), ["a", "b", "c"]),
    )
    result = WeightToolSession(req).call("inspect_training_errors", only_misclassified=True)
    assert [r["row_id"] for r in result["rows"]] == [1, 2]
    assert all(r["error"] == pytest.approx(np.log(3)) for r in result["rows"])
    req = replace(
        req,
        weights=WeightSnapshot((np.zeros((1, 2)),), (np.zeros(2),)),
        architecture={"kind": "regressor", "activation": "relu", "out_activation": "identity"},
        training_data=TrainingData(np.array([[1.0], [2.0]]), [[1.0, 2.0], [3.0, 4.0]]),
    )
    result = WeightToolSession(req).call("inspect_training_errors")
    assert result["rows"][0]["row_id"] == 1
    assert result["rows"][0]["error"] == 12.5
    assert base.get_architecture()["training_data_tools"] is True
