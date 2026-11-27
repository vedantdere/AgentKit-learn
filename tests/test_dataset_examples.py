"""Offline checks for example schemas, preprocessing isolation and agent-mode wiring."""

import csv
import hashlib
import importlib
import json
import shutil
import subprocess
import sys
from copy import deepcopy

import numpy as np
import pytest

pytestmark = [
    pytest.mark.filterwarnings("ignore:lbfgs failed:sklearn.exceptions.ConvergenceWarning"),
    pytest.mark.filterwarnings("ignore:Stochastic Optimizer:sklearn.exceptions.ConvergenceWarning"),
]


@pytest.fixture(params=["binary_classification", "multiclass_classification", "regression"])
def example(request):
    task = request.param
    return task, importlib.import_module(f"examples.{task}.train")


@pytest.fixture
def dataset_csv(example, tmp_path):
    task, demo = example
    path = tmp_path / (task + ".csv")
    features = demo.FEATURES
    target = demo.TARGET
    rng = np.random.default_rng(0)
    labels = sorted(getattr(demo, "LABELS", []))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", *features, target])
        writer.writeheader()
        for index in range(60):
            values = rng.normal(size=len(features))
            if task == "regression":
                values[6] = 1 + index % 3
                y = 25 + 2 * values[0] - values[3]
            else:
                y = labels[index % len(labels)]
                values[0] += index % len(labels)
            row = {"id": index, **dict(zip(features, values)), target: y}
            if index == 0:
                row[features[2]] = "?"
            writer.writerow(row)
    return task, demo, path


def test_schemas_and_preprocessing_fit_training_only(dataset_csv):
    task, demo, path = dataset_csv
    data = demo.load_dataset(csv_path=path)
    assert data.X.shape == (60, len(demo.FEATURES))
    assert data.missing_feature_values == 1
    assert "id" not in data.feature_names
    prepared = demo.prepare_data(data, 42)
    train, val, test = (prepared["indices"][key] for key in ("train", "validation", "test"))
    assert [len(train), len(val), len(test)] == [36, 12, 12]
    assert set(train).isdisjoint(val)
    assert set(train).isdisjoint(test)
    assert set(val).isdisjoint(test)
    assert set(train) | set(val) | set(test) == set(range(60))
    for key in ("X_train", "X_val", "X_test"):
        assert np.isfinite(prepared[key]).all()
    transformer = prepared["transform"]
    numeric = transformer.named_transformers_["numeric"] if task == "regression" else transformer
    raw_training = data.X[train, :6] if task == "regression" else data.X[train]
    imputed = numeric.named_steps["simpleimputer"].transform(raw_training)
    np.testing.assert_allclose(numeric.named_steps["standardscaler"].mean_, imputed.mean(axis=0))
    if task == "regression":
        assert prepared["X_train"].shape[1] == 9
        assert prepared["target_scaler"].mean_[0] == pytest.approx(data.y[train].mean())
    else:
        assert prepared["target_scaler"] is None


def test_sklearn_examples_run_without_model_requests(dataset_csv, monkeypatch):
    task, demo, path = dataset_csv

    def forbidden(*args, **kwargs):
        raise AssertionError("An offline example must not call a model service")

    monkeypatch.setattr(demo, "ClaudeAgent", forbidden)
    monkeypatch.setattr(demo, "ClaudeToolAgent", forbidden)
    args = demo.build_parser().parse_args(["--csv", str(path), "--offline", "--max-iter", "30"])
    report = demo.run_experiment(args)
    assert report["configuration"]["training_mode"] == "sklearn"
    assert report["data"]["split_sizes"] == {"train": 36, "validation": 12, "test": 12}
    assert "dummy_test" in report
    assert report["test"]["rmse_mpg" if task == "regression" else "log_loss"] >= 0
    json.dumps(report, allow_nan=False)


def test_agent_only_examples_share_only_transformed_training_rows(dataset_csv, monkeypatch):
    _task, demo, path = dataset_csv

    class CaptureAgent:
        def __init__(self):
            self.requests = []

        def propose(self, request):
            self.requests.append(deepcopy(request))
            return request.weights

    agent = CaptureAgent()
    monkeypatch.setattr(demo, "make_agent", lambda args: agent)
    args = demo.build_parser().parse_args(
        [
            "--csv",
            str(path),
            "--training-mode",
            "agent_only",
            "--share-training-examples",
            "--max-training-examples",
            "5",
            "--max-trials",
            "1",
        ]
    )
    report = demo.run_experiment(args)
    assert report["gradient_iterations"] == 0
    assert len(agent.requests) == 1
    examples = agent.requests[0].training_examples
    assert len(examples["X"]) == 5
    data = demo.load_dataset(csv_path=path)
    prepared = demo.prepare_data(data, 42)
    training_rows = {tuple(row) for row in prepared["X_train"]}
    other_rows = {tuple(row) for row in np.vstack([prepared["X_val"], prepared["X_test"]])}
    assert all(tuple(row) in training_rows for row in examples["X"])
    assert all(tuple(row) not in other_rows for row in examples["X"])


@pytest.fixture
def hub(tmp_path, monkeypatch):
    module = pytest.importorskip("huggingface_hub")
    constants = pytest.importorskip("huggingface_hub.constants")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    return module


def test_hub_download_uses_pinned_external_cache_and_validates_hash(
    tmp_path, monkeypatch, hub, example
):
    _, demo = example
    payload = b"csv fixture"
    path = tmp_path / "download.csv"
    path.write_bytes(payload)
    spec = {
        "dataset": "owner/example",
        "filename": "data.csv",
        "revision": "a" * 40,
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    monkeypatch.setattr(demo, "DATASET", spec)
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(path)

    monkeypatch.setattr(hub, "hf_hub_download", download)
    result, metadata = demo.dataset_file(offline=True)
    assert result == path
    assert metadata == spec
    assert calls == [
        {
            "repo_id": "owner/example",
            "repo_type": "dataset",
            "filename": "data.csv",
            "revision": "a" * 40,
            "cache_dir": str(tmp_path / "hub"),
            "local_files_only": True,
            "token": False,
        }
    ]
    path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="checksum"):
        demo.dataset_file()


def test_offline_cache_miss_never_switches_to_online(monkeypatch, hub, example):
    _, demo = example
    from huggingface_hub.errors import LocalEntryNotFoundError

    calls = []

    def missing(**kwargs):
        calls.append(kwargs)
        raise LocalEntryNotFoundError("not cached")

    monkeypatch.setattr(hub, "hf_hub_download", missing)
    with pytest.raises(FileNotFoundError, match="Hugging Face cache"):
        demo.dataset_file(offline=True)
    assert len(calls) == 1
    assert calls[0]["local_files_only"] is True


def test_hub_cache_inside_repository_is_rejected(monkeypatch, hub, example):
    _, demo = example

    def forbidden(**kwargs):
        raise AssertionError("No repository-local download is allowed")

    monkeypatch.setattr(hub, "hf_hub_download", forbidden)
    with pytest.raises(ValueError, match="outside the repository"):
        demo.dataset_file(cache_dir=demo.PROJECT_ROOT / ".data")
    monkeypatch.setattr(hub.constants, "HF_HUB_CACHE", str(demo.PROJECT_ROOT / ".cache"))
    with pytest.raises(ValueError, match="outside the repository"):
        demo.dataset_file()


def test_invalid_schema_is_actionable(tmp_path, example):
    _, demo = example
    path = tmp_path / "bad.csv"
    path.write_text("wrong,target\n1,2\n")
    with pytest.raises(ValueError, match="required columns"):
        demo.load_dataset(csv_path=path)


def test_single_copied_script_runs_outside_repository(dataset_csv, tmp_path):
    task, demo, path = dataset_csv
    copied = tmp_path / "standalone.py"
    shutil.copyfile(demo.__file__, copied)
    result = subprocess.run(
        [sys.executable, str(copied), "--csv", str(path), "--offline", "--max-iter", "30"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    report = json.loads(result.stdout)
    assert report["task"] == task
    assert report["configuration"]["training_mode"] == "sklearn"
    assert report["data"]["labeled_rows"] == 60
    assert not (tmp_path / "_shared.py").exists()
    assert not (tmp_path / "datasets.json").exists()


def test_standalone_download_only_does_not_train(dataset_csv, monkeypatch, capsys):
    _task, demo, path = dataset_csv

    def forbidden(*args, **kwargs):
        raise AssertionError("Download-only must not train or construct an agent")

    monkeypatch.setattr(demo, "run_experiment", forbidden)
    monkeypatch.setattr(
        sys, "argv", ["train.py", "--download-only", "--csv", str(path), "--offline"]
    )
    demo.main()
    assert "verified SHA-256" in capsys.readouterr().out
