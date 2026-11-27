"""Candidate-only neural-network tools. No access to the fitted model or holdout rows."""

from copy import deepcopy
from io import BytesIO
from numbers import Integral
from threading import RLock

import numpy as np

from .weights import WeightSnapshot


def _index(value, size, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value < size:
        raise ValueError(f"{name} must be an integer in [0, {size}).")
    return int(value)


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def copy_weights(weights):
    return WeightSnapshot(
        tuple(w.copy() for w in weights.coefs), tuple(b.copy() for b in weights.intercepts)
    )


def validate_weights(proposal, reference):
    if len(proposal.coefs) != len(reference.coefs) or len(proposal.intercepts) != len(
        reference.intercepts
    ):
        raise ValueError("The layer count must not change.")
    values = []
    for value, expected in zip(
        (*proposal.coefs, *proposal.intercepts), (*reference.coefs, *reference.intercepts)
    ):
        if np.iscomplexobj(value):
            raise ValueError("Weights must be real.")
        with np.errstate(over="ignore", invalid="ignore"):
            value = np.asarray(value, dtype=expected.dtype)
        if value.shape != expected.shape or not np.isfinite(value).all():
            raise ValueError("Weight shapes must be preserved and all values must be finite.")
        values.append(value.copy())
    layers = len(reference.coefs)
    return WeightSnapshot(tuple(values[:layers]), tuple(values[layers:]))


def encode_checkpoint(weights, architecture):
    import json

    stream = BytesIO()
    np.savez_compressed(
        stream,
        **{f"coef_{i}": w for i, w in enumerate(weights.coefs)},
        **{f"intercept_{i}": b for i, b in enumerate(weights.intercepts)},
        metadata=np.asarray(
            json.dumps(
                {
                    "format": "aklearn.weights.v1",
                    "architecture": architecture,
                    "validation_status": "unvalidated_candidate",
                },
                allow_nan=False,
            )
        ),
    )
    return stream.getvalue()


def _activation(values, name):
    if name == "identity":
        return values
    if name == "relu":
        return np.maximum(values, 0)
    if name == "tanh":
        return np.tanh(values)
    if name == "logistic":
        return np.exp(-np.logaddexp(0, -values))
    if name == "softmax":
        exponents = np.exp(values - values.max(axis=1, keepdims=True))
        return exponents / exponents.sum(axis=1, keepdims=True)
    if name == "exp":
        return np.exp(values)
    raise ValueError("Unsupported activation function.")


class WeightToolSession:
    """One proposal's private working tensors, checkpoint history and tool budgets.

    Only the request's explicitly shared examples are available. Edits never change
    request.weights or an estimator. Call snapshot() to submit a proposal for validation.
    """

    def __init__(
        self,
        request,
        *,
        max_tool_calls=100,
        max_forward_calls=25,
        max_read_values=4096,
        max_forward_rows=128,
        max_checkpoints=8,
        python_executor=None,
        max_exports=4,
    ):
        self.max_tool_calls = _positive(max_tool_calls, "max_tool_calls")
        self.max_forward_calls = _positive(max_forward_calls, "max_forward_calls")
        self.max_read_values = _positive(max_read_values, "max_read_values")
        self.max_forward_rows = _positive(max_forward_rows, "max_forward_rows")
        self.max_checkpoints = _positive(max_checkpoints, "max_checkpoints")
        if self.max_checkpoints < 2:
            raise ValueError("max_checkpoints must be at least 2.")
        self.max_exports = _positive(max_exports, "max_exports")
        self.architecture = deepcopy(request.architecture)
        self.examples = deepcopy(request.training_examples)
        self._reference = copy_weights(request.weights)
        self._weights = copy_weights(request.weights)
        self._checkpoints = {"initial": copy_weights(request.weights)}
        self._revision = 0
        self._current = "initial"
        self._previous = "initial"
        self._calls = self._forwards = 0
        self._lock = RLock()
        self.python_executor = python_executor
        self.exports = {}
        self.history = []

    def snapshot(self):
        with self._lock:
            return copy_weights(self._weights)

    def call(self, name, **arguments):
        with self._lock:
            if self._calls >= self.max_tool_calls:
                raise ValueError("Tool call budget exhausted.")
            if name not in TOOL_SCHEMAS:
                raise ValueError("Unknown weight tool.")
            self._calls += 1
            try:
                result = getattr(self, name)(**arguments)
            except Exception:
                self.history.append({"tool": name, "success": False})
                raise
            self.history.append({"tool": name, "success": True})
            return result

    def _commit(self, proposal):
        checked = validate_weights(proposal, self._reference)
        self._revision += 1
        name = f"edit-{self._revision}"
        self._checkpoints[name] = copy_weights(checked)
        self._previous, self._current = self._current, name
        self._weights = checked
        while len(self._checkpoints) > self.max_checkpoints:
            oldest = next(key for key in self._checkpoints if key != "initial")
            del self._checkpoints[oldest]
        return {"checkpoint": name}

    def _checkpoint(self, name):
        if name == "current":
            return self._weights
        if name not in self._checkpoints:
            raise ValueError("Unknown or expired checkpoint.")
        return self._checkpoints[name]

    def get_architecture(self):
        return {
            **deepcopy(self.architecture),
            "parameter_count": self._weights.parameter_count,
            "weight_shapes": [list(w.shape) for w in self._weights.coefs],
            "bias_shapes": [list(b.shape) for b in self._weights.intercepts],
            "checkpoint": self._current,
            "checkpoints": list(self._checkpoints),
            "shared_training_rows": 0 if self.examples is None else len(self.examples["X"]),
            "tool_calls_remaining": self.max_tool_calls - self._calls,
            "forward_calls_remaining": self.max_forward_calls - self._forwards,
            "python_enabled": self.python_executor is not None,
        }

    def _matrix(self, layer, tensor):
        layer = _index(layer, len(self._weights.coefs), "layer")
        if tensor not in {"coefs", "intercepts"}:
            raise ValueError("tensor must be coefs or intercepts.")
        return getattr(self._weights, tensor)[layer]

    def read_weights(
        self, layer, tensor="coefs", row_start=0, row_count=16, col_start=0, col_count=16
    ):
        value = self._matrix(layer, tensor)
        start = _index(row_start, value.shape[0], "row_start")
        count = _positive(row_count, "row_count")
        if value.ndim == 2:
            column = _index(col_start, value.shape[1], "col_start")
            width = _positive(col_count, "col_count")
            view = value[start : start + count, column : column + width]
        else:
            view = value[start : start + count]
        if view.size > self.max_read_values:
            raise ValueError("Read too large; request a smaller slice.")
        return {
            "shape": list(value.shape),
            "row_start": start,
            "col_start": col_start if value.ndim == 2 else None,
            "values": view.tolist(),
        }

    def write_weights(self, layer, values, tensor="coefs"):
        self._matrix(layer, tensor)  # Validate layer and tensor before indexing.
        proposal = self.snapshot()
        arrays = list(getattr(proposal, tensor))
        arrays[layer] = np.asarray(values)
        return self._commit(
            WeightSnapshot(
                tuple(arrays) if tensor == "coefs" else proposal.coefs,
                tuple(arrays) if tensor == "intercepts" else proposal.intercepts,
            )
        )

    def edit_neuron(self, layer, neuron, incoming=None, bias=None, outgoing=None):
        layer = _index(layer, len(self._weights.coefs), "layer")
        neuron = _index(neuron, self._weights.coefs[layer].shape[1], "neuron")
        if incoming is None and bias is None and outgoing is None:
            raise ValueError("Provide incoming weights, bias, or outgoing weights.")
        proposal = self.snapshot()
        if incoming is not None:
            incoming = np.asarray(incoming)
            if incoming.shape != (proposal.coefs[layer].shape[0],) or np.iscomplexobj(incoming):
                raise ValueError(
                    "Incoming weights must match the neuron's input width and be real."
                )
            proposal.coefs[layer][:, neuron] = incoming
        if bias is not None:
            if np.asarray(bias).ndim != 0 or np.iscomplexobj(bias):
                raise ValueError("bias must be a real scalar.")
            proposal.intercepts[layer][neuron] = bias
        if outgoing is not None:
            if layer + 1 == len(proposal.coefs):
                raise ValueError("Output neurons have no outgoing weight matrix.")
            outgoing = np.asarray(outgoing)
            if outgoing.shape != (proposal.coefs[layer + 1].shape[1],) or np.iscomplexobj(outgoing):
                raise ValueError("Outgoing weights must match the next layer's width and be real.")
            proposal.coefs[layer + 1][neuron, :] = outgoing
        return self._commit(proposal)

    def _forward(self, X):
        if self._forwards >= self.max_forward_calls:
            raise ValueError("Forward-pass budget exhausted.")
        if X is None:
            if self.examples is None:
                raise ValueError("Provide X explicitly or opt into sharing training examples.")
            X = self.examples["X"]
        if np.iscomplexobj(X):
            raise ValueError("Inputs must be real.")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self._weights.coefs[0].shape[0]:
            raise ValueError("X must be a matrix with the network's input width.")
        if not 0 < len(X) <= self.max_forward_rows or not np.isfinite(X).all():
            raise ValueError("Inputs must be finite and within the row budget.")
        if X.size > 1_000_000 or any(len(X) * w.shape[1] > 1_000_000 for w in self._weights.coefs):
            raise ValueError(
                "Forward pass exceeds the intermediate activation budget; use fewer rows."
            )
        self._forwards += 1
        activations = []
        with np.errstate(over="ignore", invalid="ignore"):
            for layer, (weights, bias) in enumerate(
                zip(self._weights.coefs, self._weights.intercepts)
            ):
                output = (
                    self.architecture["out_activation"]
                    if layer == len(self._weights.coefs) - 1
                    else self.architecture["activation"]
                )
                X = _activation(X @ weights + bias, output)
                if not np.isfinite(X).all():
                    raise ValueError("Forward pass produced non-finite activations.")
                activations.append(X)
        return activations

    def run_forward(self, X=None):
        output = self._forward(X)[-1]
        if output.size > self.max_read_values:
            raise ValueError("Outputs too large; use fewer rows.")
        result = {"outputs": output.tolist()}
        if self.architecture.get("kind") == "classifier":
            binary = output.shape[1] == 1
            indices = (output[:, 0] > 0.5).astype(int) if binary else output.argmax(axis=1)
            classes = self.architecture["classes"]
            result["predictions"] = [classes[int(i)] for i in indices]
            result["probabilities"] = (
                np.column_stack([1 - output[:, 0], output[:, 0]]).tolist()
                if binary
                else output.tolist()
            )
        else:
            result["predictions"] = (
                output[:, 0].tolist() if output.shape[1] == 1 else output.tolist()
            )
        return result

    def inspect_activations(self, layer, X=None, neurons=None):
        layer = _index(layer, len(self._weights.coefs), "layer")
        output = self._forward(X)[layer]
        indices = list(range(min(output.shape[1], 16))) if neurons is None else neurons
        if not indices or len(indices) > 64:
            raise ValueError("Select between 1 and 64 neurons.")
        indices = [_index(i, output.shape[1], "neuron") for i in indices]
        view = output[:, indices]
        if view.size > self.max_read_values:
            raise ValueError("Activations too large; select fewer rows or neurons.")
        return {
            "layer": layer,
            "neurons": indices,
            "values": view.tolist(),
            "mean": view.mean(axis=0).tolist(),
            "std": view.std(axis=0).tolist(),
            "min": view.min(axis=0).tolist(),
            "max": view.max(axis=0).tolist(),
        }

    def compare_checkpoints(self, left="initial", right="current"):
        before, after = self._checkpoint(left), self._checkpoint(right)
        summaries = []
        for tensor in ("coefs", "intercepts"):
            for layer, (a, b) in enumerate(zip(getattr(before, tensor), getattr(after, tensor))):
                with np.errstate(over="ignore", invalid="ignore"):
                    delta = b.astype(np.float64) - a.astype(np.float64)
                    maximum = float(np.max(np.abs(delta)))
                    norm = float(np.linalg.norm(delta))
                summaries.append(
                    {
                        "tensor": tensor,
                        "layer": layer,
                        "changed": int(np.count_nonzero(delta)),
                        "l2": norm if np.isfinite(norm) else None,
                        "max_abs": maximum if np.isfinite(maximum) else None,
                        "summary_overflow": not (np.isfinite(norm) and np.isfinite(maximum)),
                    }
                )
        return {"left": left, "right": right, "layers": summaries}

    def rollback(self, checkpoint=None):
        target = checkpoint if checkpoint is not None else self._previous
        weights = copy_weights(self._checkpoint(target))
        self._previous, self._current = self._current, target
        self._weights = weights
        return {"checkpoint": self._current}

    def export_model(self):
        if len(self.exports) >= self.max_exports:
            raise ValueError("Export budget exhausted.")
        name = f"candidate-{len(self.exports) + 1}.npz"
        self.exports[name] = encode_checkpoint(self._weights, self.architecture)
        return {
            "artifact": name,
            "bytes": len(self.exports[name]),
            "format": "aklearn.weights.v1",
            "validation_status": "unvalidated_candidate",
        }

    def execute_python(self, code):
        if self.python_executor is None:
            raise ValueError(
                "Python execution is disabled; configure enable_python=True and the Docker math image."
            )
        if not isinstance(code, str) or not code.strip() or len(code) > 32000:
            raise ValueError("Provide nonempty Python code of at most 32000 characters.")
        weights, stdout = self.python_executor.execute(self.snapshot(), code)
        return {**self._commit(weights), "stdout": stdout}


# JSON schemas are also the public tool argument contract. No host paths are accepted.
def _schema(properties=None, required=()):
    return {
        "type": "object",
        "properties": properties or {},
        "required": list(required),
        "additionalProperties": False,
    }


INT = {"type": "integer"}
STR = {"type": "string"}
NUMBERS = {"type": "array", "items": {"type": "number"}}
INPUTS = {"type": "array", "items": NUMBERS}
TOOL_SCHEMAS = {
    "get_architecture": _schema(),
    "read_weights": _schema(
        {
            "layer": INT,
            "tensor": {"enum": ["coefs", "intercepts"]},
            **{key: INT for key in ("row_start", "row_count", "col_start", "col_count")},
        },
        ["layer"],
    ),
    "write_weights": _schema(
        {
            "layer": INT,
            "values": {"anyOf": [NUMBERS, INPUTS]},
            "tensor": {"enum": ["coefs", "intercepts"]},
        },
        ["layer", "values"],
    ),
    "edit_neuron": _schema(
        {
            "layer": INT,
            "neuron": INT,
            "incoming": NUMBERS,
            "bias": {"type": "number"},
            "outgoing": NUMBERS,
        },
        ["layer", "neuron"],
    ),
    "inspect_activations": _schema(
        {"layer": INT, "X": INPUTS, "neurons": {"type": "array", "items": INT}}, ["layer"]
    ),
    "run_forward": _schema({"X": INPUTS}),
    "execute_python": _schema({"code": STR}, ["code"]),
    "compare_checkpoints": _schema({"left": STR, "right": STR}),
    "rollback": _schema({"checkpoint": STR}),
    "export_model": _schema(),
}
TOOL_DESCRIPTIONS = {
    "get_architecture": "Get architecture, tensor shapes, checkpoint names and remaining budgets.",
    "read_weights": "Read a bounded tensor slice; layer indices start at zero. Default slice is 16x16.",
    "write_weights": "Atomically replace one full coefs matrix or intercepts vector, preserving shape.",
    "edit_neuron": "Edit a neuron's incoming column, bias, and/or outgoing row atomically.",
    "inspect_activations": "Inspect selected post-activation neurons on supplied X or shared training inputs.",
    "run_forward": "Run the current candidate on X or shared training inputs. No holdout access or gradients.",
    "execute_python": "Run mathematical Python in the configured isolated Docker runtime. np, coefs and intercepts are available; edits to arrays become a candidate checkpoint.",
    "compare_checkpoints": "Compare parameter changes between named checkpoints without dumping tensors.",
    "rollback": "Restore a retained checkpoint, or undo the previous change when omitted.",
    "export_model": "Export candidate weights and architecture as a non-pickle NPZ artifact; it is not yet validation-approved.",
}
