"""Reusable inference bundles and append-only experiment records.

Joblib files are pickle based: only load bundles from trusted sources, using the
recorded dependency versions. Checksums detect corruption, not malicious authors.
"""

import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import tempfile
from copy import copy, deepcopy
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import sklearn


def _json(value):
    from .training_data import TrainingData

    if isinstance(value, TrainingData):
        return value.metadata()
    if is_dataclass(value):
        return _json(asdict(value))
    if isinstance(value, np.ndarray):
        return _json(value.tolist())
    if isinstance(value, np.generic):
        return _json(value.item())
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return {"python_type": type(value).__name__}


def _write_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(_json(value), f, indent=2, allow_nan=False)
        f.write("\n")


def _update_json(path, value):
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".status-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(_json(value), stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def verify_bundle(path):
    """Verify all manifest-listed files before deserialization; not an authenticity check."""
    root = Path(path).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("status") != "complete" or manifest.get("format_version") != 1:
        raise ValueError("Bundle is not complete or uses an unsupported format")
    for name, expected in manifest["sha256"].items():
        file = (root / name).resolve()
        if not file.is_relative_to(root) or not file.is_file():
            raise ValueError("Missing or invalid bundle file")
        if hashlib.sha256(file.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Bundle checksum mismatch: {name}")
    return manifest


def _weights(path, weights):
    with path.open("xb") as f:
        np.savez_compressed(
            f,
            **{f"coefs_{i}": w for i, w in enumerate(weights.coefs)},
            **{f"intercepts_{i}": b for i, b in enumerate(weights.intercepts)},
        )


class ModelBundle:
    """Inference on raw feature arrays, including target inverse transformation."""

    def __init__(self, model, transform, feature_names, target_scaler=None):
        self.model = model
        self.transform = transform
        self.feature_names = list(feature_names)
        self.target_scaler = target_scaler

    def _transform(self, X):
        if hasattr(X, "columns"):
            X = X[self.feature_names].to_numpy()
        return self.transform.transform(X)

    def predict(self, X):
        result = self.model.predict(self._transform(X))
        if self.target_scaler is not None:
            result = self.target_scaler.inverse_transform(np.asarray(result).reshape(-1, 1)).ravel()
        return result

    def predict_proba(self, X):
        return self.model.predict_proba(self._transform(X))


def load_bundle(path, *, trusted=False):
    """Load a caller-trusted model.joblib file or run directory; never load untrusted pickle."""
    if not trusted:
        raise ValueError("Joblib can execute code. Pass trusted=True only for a trusted artifact.")
    path = Path(path)
    file = path / "model.joblib" if path.is_dir() else path
    manifest = verify_bundle(file.parent)
    if file.name not in manifest["sha256"]:
        raise ValueError("Model file is not included in the bundle manifest")
    return joblib.load(file)


class ExperimentRecorder:
    """Write a unique run directory, then record candidate proposals as they happen."""

    def __init__(self, root, *, configuration, dataset, source_file=None):
        self.path = Path(root) / (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:12]
        )
        self.path.mkdir(parents=True, exist_ok=False, mode=0o700)
        self.started = datetime.now(timezone.utc).isoformat()
        _write_json(
            self.path / "run.json",
            {
                "status": "running",
                "started_at": self.started,
                "configuration": configuration,
                "dataset": dataset,
                "versions": {
                    "python": platform.python_version(),
                    "numpy": np.__version__,
                    "sklearn": sklearn.__version__,
                    "joblib": joblib.__version__,
                },
            },
        )
        if source_file:
            (self.path / "train.py").write_bytes(Path(source_file).read_bytes())
        (self.path / "checkpoints").mkdir()
        self.sequence = 0
        versions = {
            d.metadata["Name"]: d.version
            for d in importlib.metadata.distributions()
            if d.metadata.get("Name")
        }
        _write_json(self.path / "dependencies.json", versions)
        (self.path / "requirements.txt").write_text(
            "\n".join(
                f"{name}=={version}"
                for name, version in sorted(versions.items())
                if name.lower() != "aklearn"
            )
            + "\n"
        )
        package = Path(__file__).resolve().parent
        for file in package.rglob("*.py"):
            target = self.path / "source" / "src" / "aklearn" / file.relative_to(package)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, target)
        project = package.parent.parent
        for name in ["pyproject.toml", "README.md", "LICENSE"]:
            if (project / name).is_file():
                shutil.copyfile(project / name, self.path / "source" / name)
        try:
            commit = subprocess.check_output(
                ["git", "-C", str(project), "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            commit = None
        _write_json(
            self.path / "runtime.json",
            {
                "platform": platform.platform(),
                "python": platform.python_version(),
                "aklearn_version": versions.get("aklearn"),
                "source_commit": commit,
                "note": "source/ captures the current Python package, including uncommitted changes.",
            },
        )

    def wrap_agent(self, agent):
        if agent is None:
            return None
        recorder = self

        class RecordingAgent:
            verbose = getattr(agent, "verbose", False)
            allow_training_data_tools = getattr(agent, "allow_training_data_tools", False)

            def propose(self, request):
                prefix = recorder.path / "checkpoints" / f"trial-{request.trial:04d}"
                _write_json(prefix.with_suffix(".request.json"), request)
                _weights(prefix.with_suffix(".before.npz"), request.weights)
                original = getattr(agent, "event_callback", None)

                def event(message):
                    recorder.sequence += 1
                    with (recorder.path / "sdk-events.jsonl").open("a", encoding="utf-8") as f:
                        f.write(
                            json.dumps(
                                {
                                    "sequence": recorder.sequence,
                                    "time": datetime.now(timezone.utc).isoformat(),
                                    "type": type(message).__name__,
                                    "message": _json(message),
                                },
                                allow_nan=False,
                            )
                            + "\n"
                        )
                    if original is not None:
                        original(message)

                original_tool = getattr(agent, "tool_callback", None)
                tool_index = 0

                def tool_event(record, snapshot):
                    nonlocal tool_index
                    tool_index += 1
                    step = (
                        recorder.path
                        / "checkpoints"
                        / f"trial-{request.trial:04d}-tool-{tool_index:04d}"
                    )
                    _write_json(step.with_suffix(".json"), record)
                    _weights(step.with_suffix(".npz"), snapshot)
                    if original_tool is not None:
                        original_tool(record, snapshot)

                supports_tools = hasattr(agent, "tool_callback")
                if supports_tools:
                    agent.tool_callback = tool_event
                supports_events = hasattr(agent, "event_callback")
                if supports_events:
                    agent.event_callback = event
                try:
                    proposal = agent.propose(request)
                    _weights(prefix.with_suffix(".candidate.npz"), proposal)
                    return proposal
                finally:
                    if supports_tools:
                        agent.tool_callback = original_tool
                    if supports_events:
                        agent.event_callback = original
                    _write_json(
                        prefix.with_suffix(".tools.json"), getattr(agent, "last_tool_history_", [])
                    )
                    for name, value in getattr(agent, "last_exports_", {}).items():
                        # File names come from the library, never permit agent-controlled paths.
                        if Path(name).name != name:
                            raise ValueError("Invalid export file name")
                        with (
                            recorder.path / "checkpoints" / f"trial-{request.trial:04d}-{name}"
                        ).open("xb") as f:
                            f.write(value)

        return RecordingAgent()

    def save_data(self, data, prepared):
        _write_json(
            self.path / "schema.json",
            {
                "raw_features": data.feature_names,
                "transformed_features": prepared["feature_names"],
                "splits": prepared["indices"],
            },
        )
        # Explicitly saved example data supports exact split and prediction verification.
        with (self.path / "data.npz").open("xb") as f:
            np.savez_compressed(
                f,
                X=data.X,
                y=data.y,
                **{
                    k: prepared[k]
                    for k in ["X_train", "X_val", "X_test", "y_train", "y_val", "y_test"]
                },
            )

    def fail(self, error):
        run = json.loads((self.path / "run.json").read_text())
        run.update(
            status="failed",
            finished_at=datetime.now(timezone.utc).isoformat(),
            error_type=type(error).__name__,
        )
        _update_json(self.path / "run.json", run)
        _write_json(
            self.path / "failure.json",
            {
                "status": "failed",
                "error_type": type(error).__name__,
                "finished_at": datetime.now(timezone.utc).isoformat(),
            },
        )

    def finish(self, model, prepared, feature_names, report, *, baseline=None, dummy=None):
        def bundle(fitted):
            # Exclude adapters, API clients, callbacks and agent-local state from pickle.
            clean = copy(fitted)
            if hasattr(clean, "agent"):
                clean.agent = None
            return ModelBundle(
                deepcopy(clean), prepared["transform"], feature_names, prepared["target_scaler"]
            )

        joblib.dump(bundle(model), self.path / "model.joblib", compress=3)
        _weights(self.path / "weights.npz", model.get_weights())
        _write_json(self.path / "weights.json", model.get_weights().to_dict())
        _write_json(
            self.path / "model-parameters.json",
            {k: v for k, v in model.get_params(deep=False).items() if k != "agent"},
        )
        _write_json(self.path / "metrics.json", report)
        _write_json(self.path / "trials.json", model.history_)
        if baseline is not None:
            joblib.dump(bundle(baseline), self.path / "sklearn-reference.joblib", compress=3)
            _weights(self.path / "sklearn-reference-weights.npz", baseline.get_weights())
        if dummy is not None:
            joblib.dump(bundle(dummy), self.path / "dummy.joblib", compress=3)
        _write_json(
            self.path / "architecture.json",
            {
                "layers": [model.coefs_[0].shape[0]] + [w.shape[1] for w in model.coefs_],
                "activation": model.activation,
                "output_activation": model.out_activation_,
                "classes": getattr(model, "classes_", None),
                "dtype": str(model.coefs_[0].dtype),
                "selected_trial": max((t.trial for t in model.history_ if t.accepted), default=0),
            },
        )
        run = json.loads((self.path / "run.json").read_text())
        run.update(status="complete", finished_at=datetime.now(timezone.utc).isoformat())
        _update_json(self.path / "run.json", run)
        (self.path / "README.txt").write_text(
            "Trusted local experiment bundle. model.joblib includes fitted preprocessing and final selected MLP.\n"
            "Load with: from aklearn.artifacts import load_bundle; model = load_bundle(RUN_DIR, trusted=True)\n"
            "Call model.predict(raw_feature_rows); classifier bundles also provide predict_proba.\n"
            "Use schema.json for raw feature order. Regression predictions are inverse-scaled.\n"
            "Joblib is pickle: never load files from an untrusted source. Match run.json dependency versions.\n"
            "data.npz, requests and SDK/tool records may contain shared data. Credentials/environment are not captured.\n"
            "Candidate checkpoints can be rejected; model.joblib and weights.npz are the selected final model.\n"
        )

        files = {
            str(p.relative_to(self.path)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in self.path.rglob("*")
            if p.is_file()
        }
        _write_json(
            self.path / "manifest.json",
            {
                "format_version": 1,
                "status": "complete",
                "started_at": self.started,
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "sha256": files,
            },
        )
