"""An explicitly opted-in copy of the training partition, never a holdout handle."""

import numpy as np
from scipy import sparse
from sklearn.utils.validation import check_consistent_length


class TrainingData:
    def __init__(self, X, y):
        check_consistent_length(X, y)
        if np.iscomplexobj(X.data if sparse.issparse(X) else X):
            raise ValueError("Training inputs must be real")
        self.feature_names = list(map(str, X.columns)) if hasattr(X, "columns") else None
        self.X = X.copy() if sparse.issparse(X) else np.asarray(X, dtype=float).copy()
        self.y = np.asarray(y).copy()
        if self.X.ndim != 2 or self.y.ndim not in {1, 2} or not len(self.y):
            raise ValueError("Training data must contain a nonempty feature matrix and targets")

    def inputs(self, indices):
        rows = self.X[indices]
        return rows.toarray() if sparse.issparse(rows) else rows.copy()

    def metadata(self):
        return {
            "partition": "training",
            "rows": len(self.y),
            "features": self.X.shape[1],
            "feature_names": self.feature_names,
        }
