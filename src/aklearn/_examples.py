"""Bounded, training-partition-only examples for explicit agent data sharing."""

import json

import numpy as np
from scipy import sparse
from sklearn.utils import _safe_indexing, check_random_state


def sample_training_examples(X, y, *, limit, random_state):
    """Copy a uniform sample without replacement; densify only selected sparse rows."""
    count = X.shape[0] if hasattr(X, "shape") else len(X)
    indices = check_random_state(random_state).choice(count, size=min(limit, count), replace=False)
    inputs = _safe_indexing(X, indices)
    targets = _safe_indexing(y, indices)
    inputs = inputs.toarray() if sparse.issparse(inputs) else np.asarray(inputs)
    examples = {"X": inputs.tolist(), "y": np.asarray(targets).tolist()}
    if hasattr(X, "columns"):
        examples["feature_names"] = [str(column) for column in X.columns]
    # Ensure numpy values have become JSON primitives, and never serialize NaN/Infinity.
    # Copies here and in each request prevent a custom agent changing future trials/data.
    return json.loads(json.dumps(examples, allow_nan=False))
