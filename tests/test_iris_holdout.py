"""Compare both modes on the complete identical fixed holdout, without model calls."""

import importlib
from types import SimpleNamespace

import numpy as np
from sklearn.datasets import load_iris


def test_iris_agent_and_baseline_use_full_same_test_set(tmp_path, monkeypatch):
    demo = importlib.import_module("examples.multiclass_classification.train")
    iris = load_iris()
    labels = np.array(["Iris-" + name for name in iris.target_names])[iris.target]
    data = SimpleNamespace(
        X=iris.data,
        y=labels,
        feature_names=demo.FEATURES,
        source={"dataset": "test-iris"},
        missing_feature_values=0,
        dropped_missing_targets=0,
    )
    monkeypatch.setattr(demo, "load_dataset", lambda **kwargs: data)
    requests = []

    class IdentityAgent:
        verbose = False

        def propose(self, request):
            requests.append(request)
            return request.weights

    monkeypatch.setattr(demo, "make_agent", lambda args: IdentityAgent())
    fit_sizes = []
    original_fit = demo.MLPClassifier.fit

    def capture_fit(self, X, y, *args, **kwargs):
        fit_sizes.append(len(y))
        return original_fit(self, X, y, *args, **kwargs)

    monkeypatch.setattr(demo.MLPClassifier, "fit", capture_fit)
    args = demo.build_parser().parse_args(
        [
            "--training-mode",
            "agent_only",
            "--max-trials",
            "1",
            "--compare-baseline",
            "--share-training-examples",
            "--max-training-examples",
            "16",
            "--quiet",
            "--artifact-dir",
            str(tmp_path / "runs"),
        ]
    )
    report = demo.run_experiment(args)
    assert fit_sizes == [90, 90]
    expected = demo.prepare_data(data, args.seed)
    agent, baseline = report["test"], report["sklearn_reference_test"]
    assert agent["evaluated_rows"] == baseline["evaluated_rows"] == 30
    assert len(requests[0].training_examples["X"]) == 16
    assert agent["row_indices"] == baseline["row_indices"] == expected["indices"]["test"].tolist()
    assert agent["actual"] == baseline["actual"] == data.y[expected["indices"]["test"]].tolist()
    assert not set(agent["row_indices"]).intersection(expected["indices"]["train"])
    assert not set(agent["row_indices"]).intersection(expected["indices"]["validation"])
    for metrics in [agent, baseline, report["dummy_test"]]:
        assert len(metrics["predicted"]) == len(metrics["probabilities"]) == 30
        assert np.asarray(metrics["confusion_matrix"]).sum() == 30
