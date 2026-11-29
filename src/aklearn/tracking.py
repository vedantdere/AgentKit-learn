"""Opt-in scalar experiment tracking; optional packages are imported only on use."""

import importlib
import math
import warnings
from contextlib import suppress
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
from numbers import Real
from pathlib import Path
from uuid import uuid4

_ACTIVE = ContextVar("aklearn_tracker", default=None)
_FIT = ContextVar("aklearn_tracking_fit", default="refinement")


class ExperimentTracker:
    """Select backends=(), ('wandb',), ('tensorboard',), or both.

    Explicitly configured contexts own their writers/runs and always close them.
    No dataset, prompt, weight artifact or SDK text is submitted by this adapter.
    W&B itself may collect normal run metadata; online mode requires authentication.
    """

    def __init__(
        self,
        backends=(),
        *,
        log_dir="artifacts/tracking",
        project="aklearn",
        entity=None,
        name=None,
        wandb_mode="online",
        config=None,
    ):
        if isinstance(backends, str):
            backends = {"none": (), "both": ("wandb", "tensorboard")}.get(backends, (backends,))
        self.backends = tuple(dict.fromkeys(backends))
        if set(self.backends) - {"wandb", "tensorboard"}:
            raise ValueError("Choose none, wandb, tensorboard or both")
        if wandb_mode not in {"online", "offline", "disabled"}:
            raise ValueError("wandb_mode must be online, offline or disabled")
        self.wandb_mode = wandb_mode
        self.log_dir = Path(log_dir)
        self.project, self.entity, self.name = project, entity, name
        self.config = config or {}
        self.writer = self.run = None
        self.path = None
        self._token = None
        self._step = 0
        self._fits = 0

    @property
    def enabled(self):
        return bool(self.backends)

    def __enter__(self):
        if self._token is not None:
            raise RuntimeError("Tracker context is already active")
        if not self.enabled:
            self._token = _ACTIVE.set(None)  # explicit off also overrides outer context
            return self
        modules = {}
        for backend in self.backends:
            if backend == "wandb" and self.wandb_mode == "disabled":
                continue
            try:
                modules[backend] = importlib.import_module(
                    "tensorboardX" if backend == "tensorboard" else "wandb"
                )
            except ImportError:
                raise ImportError(
                    f"Install optional tracking dependency: pip install 'aklearn[{backend}]'"
                ) from None
        if not modules:
            self._token = _ACTIVE.set(None)
            return self
        self.path = self.log_dir / (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:12]
        )
        self.path.mkdir(parents=True, exist_ok=False)
        try:
            if "tensorboard" in modules:
                self.writer = modules["tensorboard"].SummaryWriter(
                    logdir=str(self.path / "tensorboard")
                )
            if "wandb" in modules:
                wandb = modules["wandb"]
                self.run = wandb.init(
                    project=self.project,
                    entity=self.entity,
                    name=self.name,
                    mode=self.wandb_mode,
                    dir=str(self.path),
                    config=self.config,
                    save_code=False,
                    reinit="create_new",
                    settings=wandb.Settings(disable_git=True, disable_code=True),
                )
            self._token = _ACTIVE.set(self)
            return self
        except BaseException:
            self.close(failed=True)
            raise

    def log(self, metrics):
        """Log finite scalar values only, with one monotonic shared event step."""
        values = {
            key: float(value)
            for key, value in metrics.items()
            if isinstance(value, Real) and math.isfinite(value)
        }
        if not values:
            return
        if self.writer is not None:
            try:
                for key, value in values.items():
                    self.writer.add_scalar(key, value, global_step=self._step)
                self.writer.flush()
            except Exception as error:  # noqa: BLE001 - third-party logging must not fail training.
                warnings.warn(
                    f"TensorBoard logging disabled after {type(error).__name__}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                with suppress(Exception):
                    self.writer.close()
                self.writer = None
        if self.run is not None:
            try:
                self.run.log(values, step=self._step)
            except Exception as error:  # noqa: BLE001 - third-party logging must not fail training.
                warnings.warn(
                    f"W&B logging disabled after {type(error).__name__}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                with suppress(Exception):
                    self.run.finish(exit_code=1)
                self.run = None
        self._step += 1

    def log_report(self, report):
        """Submit aggregate metrics; exclude row predictions, raw data and paths."""
        values = {}
        for section in ["test", "dummy_test", "sklearn_reference_test"]:
            for key, value in report.get(section, {}).items():
                if isinstance(value, Real):
                    values[f"{section}/{key}"] = value
        self.log(values)

    def close(self, *, failed=False):
        writer, run = self.writer, self.run
        self.writer = self.run = None
        if writer is not None:
            try:
                try:
                    writer.flush()
                finally:
                    writer.close()
            except Exception as error:  # noqa: BLE001 - third-party logging must not fail training.
                warnings.warn(
                    f"TensorBoard close failed: {type(error).__name__}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        if run is not None:
            try:
                run.finish(exit_code=1 if failed else 0)
            except Exception as error:  # noqa: BLE001 - third-party logging must not fail training.
                warnings.warn(
                    f"W&B close failed: {type(error).__name__}", RuntimeWarning, stacklevel=2
                )

    def __exit__(self, exc_type, exc, traceback):
        if self._token is not None:
            _ACTIVE.reset(self._token)
            self._token = None
        self.close(failed=exc_type is not None)
        return False


def track_trial(trial, score, accepted, best_score=None, *, error=False):
    tracker = _ACTIVE.get()
    if tracker is not None:
        prefix = _FIT.get()
        tracker.log(
            {
                f"{prefix}/trial": trial,
                f"{prefix}/validation_score": score,
                f"{prefix}/accepted": accepted,
                f"{prefix}/best_score": best_score,
                f"{prefix}/error": error,
            }
        )


def tracked_training(function):
    """Instrument estimator fit or weight refinement without changing sklearn parameters."""

    @wraps(function)
    def wrapped(*args, **kwargs):
        tracker = _ACTIVE.get()
        if tracker is None:
            return function(*args, **kwargs)
        tracker._fits += 1
        prefix = f"fit_{tracker._fits}"
        token = _FIT.set(prefix)
        tracker.log({f"{prefix}/started": 1})
        try:
            result = function(*args, **kwargs)
            model = result.model if hasattr(result, "model") else result
            if hasattr(result, "additional_gradient_iterations"):
                # Refinement retains the parent's loss curve; it is not new training.
                tracker.log(
                    {
                        f"{prefix}/completed": 1,
                        f"{prefix}/original_iterations": getattr(model, "n_iter_", None),
                        f"{prefix}/additional_gradient_iterations": result.additional_gradient_iterations,
                        f"{prefix}/best_score": result.best_score,
                    }
                )
            else:
                for epoch, loss in enumerate(getattr(model, "loss_curve_", []), 1):
                    tracker.log({f"{prefix}/epoch": epoch, f"{prefix}/training_loss": loss})
                tracker.log(
                    {
                        f"{prefix}/completed": 1,
                        f"{prefix}/iterations": getattr(model, "n_iter_", None),
                        f"{prefix}/final_training_loss": getattr(model, "loss_", None),
                        f"{prefix}/best_score": getattr(model, "best_score_", None),
                    }
                )
            return result
        except BaseException:
            tracker.log({f"{prefix}/failed": 1})
            raise
        finally:
            _FIT.reset(token)

    return wrapped


def add_tracking_arguments(parser):
    parser.add_argument(
        "--tracking", choices=["none", "wandb", "tensorboard", "both"], default="none"
    )
    parser.add_argument("--tracking-dir", type=Path, default=Path("artifacts/tracking"))
    parser.add_argument("--wandb-project", default="aklearn")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="online")
    parser.add_argument("--run-name")


def tracker_from_args(args):
    # Explicit safe config, never vars(args), environment variables or dataset rows.
    config = {
        key: getattr(args, key)
        for key in [
            "training_mode",
            "seed",
            "hidden_units",
            "solver",
            "max_iter",
            "max_trials",
            "model",
            "share_training_examples",
            "max_training_examples",
        ]
        if hasattr(args, key)
    }
    return ExperimentTracker(
        getattr(args, "tracking", "none"),
        log_dir=getattr(args, "tracking_dir", "artifacts/tracking"),
        project=getattr(args, "wandb_project", "aklearn"),
        entity=getattr(args, "wandb_entity", None),
        name=getattr(args, "run_name", None),
        wandb_mode=getattr(args, "wandb_mode", "online"),
        config=config,
    )
