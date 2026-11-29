"""Tracking preferences must preserve training semantics and data boundaries."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from aklearn import ExperimentTracker, MLPRegressor, refine_weights, tracking


@pytest.fixture
def backends(monkeypatch):
    writer, run = Mock(), Mock()
    modules = {
        "tensorboardX": SimpleNamespace(SummaryWriter=Mock(return_value=writer)),
        "wandb": SimpleNamespace(init=Mock(return_value=run), Settings=lambda **kwargs: kwargs),
    }
    monkeypatch.setattr(tracking.importlib, "import_module", lambda name: modules[name])
    return writer, run, modules


def test_disabled_requires_no_imports_or_files(tmp_path, monkeypatch):
    def forbidden(name):
        raise AssertionError("must not import backend")

    monkeypatch.setattr(tracking.importlib, "import_module", forbidden)
    with ExperimentTracker("none", log_dir=tmp_path / "off") as tracker:
        tracker.log({"loss": 1.0})
    assert tracker.path is None
    assert not (tmp_path / "off").exists()


@pytest.mark.parametrize("preference", ["wandb", "tensorboard", "both"])
def test_backend_selection_scalar_filter_and_cleanup(preference, backends, tmp_path):
    writer, run, modules = backends
    with ExperimentTracker(
        preference, wandb_mode="offline", log_dir=tmp_path, project="test"
    ) as tracker:
        tracker.log({"loss": 0.5, "row": [1, 2], "token": "secret", "bad": float("nan")})
        tracker.log_report({"test": {"r2": 0.8, "actual": [1, 2]}, "artifacts": "PRIVATE"})
    if preference in {"wandb", "both"}:
        assert modules["wandb"].init.call_args.kwargs["mode"] == "offline"
        assert run.log.call_args_list[0].args[0] == {"loss": 0.5}
        assert run.log.call_args_list[1].args[0] == {"test/r2": 0.8}
        assert run.log.call_args_list[1].kwargs["step"] == 1
        run.finish.assert_called_once_with(exit_code=0)
    else:
        modules["wandb"].init.assert_not_called()
    if preference in {"tensorboard", "both"}:
        writer.close.assert_called_once()
        assert writer.add_scalar.call_count == 2
    else:
        writer.add_scalar.assert_not_called()


def test_failed_training_closes_run_and_writer(backends, tmp_path):
    writer, run, _ = backends
    with pytest.raises(ValueError), ExperimentTracker("both", log_dir=tmp_path):
        raise ValueError("private details")
    run.finish.assert_called_once_with(exit_code=1)
    writer.close.assert_called_once()
    assert tracking._ACTIVE.get() is None


def test_trial_metrics_and_no_tracker_attached_to_model(backends, tmp_path):
    _, run, _ = backends

    class Agent:
        verbose = False

        def propose(self, request):
            return request.weights

    with ExperimentTracker("wandb", log_dir=tmp_path):
        X = np.arange(8.0).reshape(-1, 1)
        model = MLPRegressor(
            hidden_layer_sizes=(2,), training_mode="agent_only", agent=Agent(), max_trials=1
        )
        model.fit(X[:6], X[:6, 0], X_val=X[6:], y_val=X[6:, 0])
        refined = refine_weights(model, agent=Agent(), X_val=X[6:], y_val=X[6:, 0], max_trials=1)
    metrics = [call.args[0] for call in run.log.call_args_list]
    assert any("fit_1/trial" in event for event in metrics)
    assert any("fit_2/trial" in event for event in metrics)
    assert all("tracker" not in name for name in model.__dict__)
    assert len(refined.history) == 2
    assert model.history_[1].accepted is False
    assert "coefs" not in json.dumps(metrics)


def test_runtime_backend_error_does_not_turn_proposal_into_failure(backends, tmp_path):
    _, run, _ = backends
    run.log.side_effect = RuntimeError("private details")
    with ExperimentTracker("wandb", log_dir=tmp_path) as tracker:
        with pytest.warns(RuntimeWarning, match="disabled"):
            tracker.log({"loss": 1.0})
        tracker.log({"loss": 0.5})
    assert run.log.call_count == 1
    run.finish.assert_called_once_with(exit_code=1)


def test_disabled_wandb_does_not_import_or_create_run(backends, tmp_path):
    _, _, modules = backends
    with ExperimentTracker("wandb", wandb_mode="disabled", log_dir=tmp_path / "off") as tracker:
        assert tracker.path is None
    modules["wandb"].init.assert_not_called()
    assert not (tmp_path / "off").exists()


def test_missing_selected_dependency_fails_before_training(monkeypatch, tmp_path):
    def missing(name):
        raise ImportError("missing")

    monkeypatch.setattr(tracking.importlib, "import_module", missing)
    with (
        pytest.raises(ImportError, match=r"aklearn\[wandb\]"),
        ExperimentTracker("wandb", log_dir=tmp_path),
    ):
        raise AssertionError("must not enter")
    assert tracking._ACTIVE.get() is None


def test_failed_second_backend_initialization_closes_first(backends, tmp_path):
    writer, _, modules = backends
    modules["wandb"].init.side_effect = RuntimeError("cannot initialize")
    with pytest.raises(RuntimeError), ExperimentTracker("both", log_dir=tmp_path):
        raise AssertionError("must not enter")
    writer.close.assert_called_once()
    assert tracking._ACTIVE.get() is None


def test_explicit_off_restores_outer_context(backends, tmp_path):
    _, run, _ = backends
    with ExperimentTracker("wandb", log_dir=tmp_path) as outer:
        with ExperimentTracker("none"):
            tracking.track_trial(1, -1, True)
        assert tracking._ACTIVE.get() is outer
        tracking.track_trial(2, -0.5, True)
    assert run.log.call_count == 1


def test_refinement_does_not_log_parent_loss_curve_as_new_epochs(backends, tmp_path):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPRegressor as SklearnMLP

    X = np.arange(6.0).reshape(-1, 1)
    with pytest.warns(ConvergenceWarning):
        model = SklearnMLP(hidden_layer_sizes=(2,), max_iter=2, random_state=0).fit(X, X[:, 0])

    class Agent:
        verbose = False

        def propose(self, request):
            return request.weights

    _, run, _ = backends
    with ExperimentTracker("wandb", log_dir=tmp_path):
        refine_weights(model, agent=Agent(), X_val=X, y_val=X[:, 0], max_trials=1)
    metrics = [c.args[0] for c in run.log.call_args_list]
    assert not any("fit_1/training_loss" in m for m in metrics)
    assert any(m.get("fit_1/additional_gradient_iterations") == 0 for m in metrics)
