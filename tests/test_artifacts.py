"""Round-trip inference and checkpoints must survive after example process exit."""

import json
from dataclasses import replace

import numpy as np
import pytest
from test_agents import request

from aklearn.artifacts import ExperimentRecorder, load_bundle, verify_bundle


def test_trusted_load_required_and_manifest_detects_tampering(tmp_path):
    with pytest.raises(ValueError, match="trusted"):
        load_bundle(tmp_path)


@pytest.mark.filterwarnings("ignore:lbfgs failed")
def test_example_bundles_round_trip_all_tasks(dataset_csv, tmp_path):
    # Fixture is shared explicitly below from the dataset example tests.
    task, demo, csv = dataset_csv
    args = demo.build_parser().parse_args(
        [
            "--csv",
            str(csv),
            "--offline",
            "--max-iter",
            "30",
            "--compare-baseline",
            "--artifact-dir",
            str(tmp_path / "runs"),
        ]
    )
    report = demo.run_experiment(args)
    root = report["artifacts"]
    bundle = load_bundle(root, trusted=True)
    data = demo.load_dataset(csv_path=csv)
    prepared = demo.prepare_data(data, args.seed)
    test = prepared["indices"]["test"]
    prediction = bundle.predict(data.X[test])
    if task == "regression":
        metrics = demo.regression_metrics(prediction, data.y[test])
    else:
        from sklearn.metrics import accuracy_score, log_loss

        metrics = {
            "accuracy": accuracy_score(data.y[test], prediction),
            "log_loss": log_loss(data.y[test], bundle.predict_proba(data.X[test])),
        }
    for name, value in metrics.items():
        assert value == pytest.approx(report["test"][name])
    from pathlib import Path

    path = Path(root)
    assert bundle.model.agent is None
    assert json.loads((path / "run.json").read_text())["status"] == "complete"
    assert (path / "source/src/aklearn/artifacts.py").is_file()
    assert (path / "sklearn-reference.joblib").is_file()
    with np.load(path / "weights.npz", allow_pickle=False) as weights:
        np.testing.assert_array_equal(weights["coefs_0"], bundle.model.coefs_[0])
    with np.load(path / "data.npz", allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["y"], data.y)
    manifest = verify_bundle(path)
    assert "README.txt" in manifest["sha256"]
    (path / "weights.npz").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        load_bundle(path, trusted=True)


def test_record_candidate_events_and_failure_preserves_checkpoint(tmp_path):
    recorder = ExperimentRecorder(tmp_path, configuration={"model": "test"}, dataset={})
    req = request()
    received = []

    class Agent:
        event_callback = None
        tool_callback = None

        def propose(self, request):
            self.event_callback({"text": "public event"})
            self.tool_callback({"tool": "edit_neuron", "success": True}, request.weights)
            return replace(request.weights, coefs=tuple(w + 1 for w in request.weights.coefs))

    agent = Agent()
    agent.event_callback = received.append
    original = agent.event_callback
    wrapper = recorder.wrap_agent(agent)
    wrapper.propose(req)
    assert agent.event_callback is original
    assert agent.tool_callback is None
    assert (recorder.path / "checkpoints" / f"trial-{req.trial:04d}-tool-0001.npz").is_file()
    assert received == [{"text": "public event"}]
    assert (recorder.path / "sdk-events.jsonl").is_file()
    prefix = recorder.path / "checkpoints" / f"trial-{req.trial:04d}"
    with np.load(prefix.with_suffix(".candidate.npz")) as candidate:
        np.testing.assert_array_equal(candidate["coefs_0"], req.weights.coefs[0] + 1)
    recorder.fail(RuntimeError("do not persist arbitrary exception credentials"))
    status = json.loads((recorder.path / "run.json").read_text())
    assert status["status"] == "failed"
    assert status["error_type"] == "RuntimeError"
    assert "credentials" not in (recorder.path / "failure.json").read_text()


# Reuse synthetic test fixtures, never fetch remote data for persistence tests.
pytest_plugins = ["test_dataset_examples"]


def test_agent_example_keeps_rejected_candidate_and_selected_weights(
    dataset_csv, tmp_path, monkeypatch
):
    _task, demo, csv = dataset_csv

    class Agent:
        def propose(self, request):
            # Unchanged weights must be rejected by the strict improvement gate.
            return request.weights

    monkeypatch.setattr(demo, "make_agent", lambda args: Agent())
    args = demo.build_parser().parse_args(
        [
            "--csv",
            str(csv),
            "--training-mode",
            "agent_only",
            "--max-trials",
            "1",
            "--artifact-dir",
            str(tmp_path / "runs"),
        ]
    )
    report = demo.run_experiment(args)
    from pathlib import Path

    path = Path(report["artifacts"])
    assert report["validation"]["trials"][1]["accepted"] is False
    with (
        np.load(path / "checkpoints/trial-0001.candidate.npz") as candidate,
        np.load(path / "weights.npz") as final,
    ):
        np.testing.assert_array_equal(candidate["coefs_0"], final["coefs_0"])
    verify_bundle(path)


def test_failed_example_leaves_proposal_start_and_failed_status(dataset_csv, tmp_path, monkeypatch):
    _task, demo, csv = dataset_csv

    class Agent:
        def propose(self, request):
            raise RuntimeError("provider failure")

    monkeypatch.setattr(demo, "make_agent", lambda args: Agent())
    args = demo.build_parser().parse_args(
        [
            "--csv",
            str(csv),
            "--training-mode",
            "agent_only",
            "--max-trials",
            "1",
            "--artifact-dir",
            str(tmp_path / "runs"),
        ]
    )
    with pytest.raises(RuntimeError):
        demo.run_experiment(args)
    (path,) = (tmp_path / "runs").iterdir()
    assert json.loads((path / "run.json").read_text())["status"] == "failed"
    assert (path / "checkpoints/trial-0001.before.npz").exists()
    assert not (path / "manifest.json").exists()


@pytest.mark.filterwarnings("ignore:lbfgs failed")
def test_checkpoint_refinement_uses_exact_weights_without_fit(dataset_csv, tmp_path, monkeypatch):
    from pathlib import Path

    from aklearn.refinement import refine_checkpoint

    _task, demo, csv = dataset_csv
    args = demo.build_parser().parse_args(
        [
            "--csv",
            str(csv),
            "--offline",
            "--max-iter",
            "30",
            "--compare-baseline",
            "--artifact-dir",
            str(tmp_path / "initial"),
        ]
    )
    first = demo.run_experiment(args)
    checkpoint = Path(first["artifacts"]) / "sklearn-reference.joblib"
    before = load_bundle(checkpoint, trusted=True)
    received = []

    class IdentityAgent:
        verbose = False

        def propose(self, request):
            received.append(request)
            return request.weights

    def no_fit(*args, **kwargs):
        raise AssertionError("Checkpoint refinement must not train sklearn")

    monkeypatch.setattr(type(before.model), "fit", no_fit)
    report = refine_checkpoint(
        checkpoint,
        agent=IdentityAgent(),
        trusted=True,
        weights=checkpoint.parent / "sklearn-reference-weights.npz",
        max_trials=1,
        share_training_examples=True,
        max_training_examples=3,
        artifact_dir=tmp_path / "refined",
    )
    assert report["additional_gradient_iterations"] == 0
    assert report["gradient_iterations"] == before.model.n_iter_
    assert report["validation"]["trials"][1]["accepted"] is False
    assert len(received[0].training_examples["X"]) == 3
    for original, passed in zip(before.model.coefs_, received[0].weights.coefs):
        np.testing.assert_array_equal(original, passed)
    after = load_bundle(report["artifacts"], trusted=True)
    raw = demo.load_dataset(csv_path=csv).X
    np.testing.assert_array_equal(before.predict(raw), after.predict(raw))
    verify_bundle(checkpoint.parent)
