"""Copy and validate scikit-learn's public MLP weight attributes."""

from dataclasses import dataclass

import numpy as np
from sklearn.utils.validation import check_is_fitted


@dataclass(frozen=True)
class WeightSnapshot:
    coefs: tuple[np.ndarray, ...]
    intercepts: tuple[np.ndarray, ...]

    @classmethod
    def from_estimator(cls, estimator):
        check_is_fitted(estimator, ["coefs_", "intercepts_"])
        return cls(
            tuple(w.copy() for w in estimator.coefs_),
            tuple(b.copy() for b in estimator.intercepts_),
        )

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or set(data) != {"coefs", "intercepts"}:
            raise ValueError("A proposal must contain exactly coefs and intercepts.")
        if not isinstance(data["coefs"], list) or not isinstance(data["intercepts"], list):
            raise TypeError("Weights must be lists of layer arrays.")
        return cls(
            tuple(np.asarray(w, dtype=float) for w in data["coefs"]),
            tuple(np.asarray(b, dtype=float) for b in data["intercepts"]),
        )

    @property
    def parameter_count(self):
        return sum(w.size for w in (*self.coefs, *self.intercepts))

    def to_dict(self):
        return {
            "coefs": [w.tolist() for w in self.coefs],
            "intercepts": [b.tolist() for b in self.intercepts],
        }

    def apply_to(self, estimator):
        """Validate every array before changing anything; preserve the fitted architecture."""
        check_is_fitted(estimator, ["coefs_", "intercepts_"])
        if len(self.coefs) != len(estimator.coefs_) or len(self.intercepts) != len(
            estimator.intercepts_
        ):
            raise ValueError("Proposal layer count does not match the fitted MLP.")
        converted = []
        for proposed, reference in zip(
            (*self.coefs, *self.intercepts), (*estimator.coefs_, *estimator.intercepts_)
        ):
            if np.iscomplexobj(proposed):
                raise ValueError("Weights must be real numbers.")
            with np.errstate(over="ignore", invalid="ignore"):
                value = np.asarray(proposed, dtype=reference.dtype)
            if value.shape != reference.shape:
                raise ValueError(f"Weight shape {value.shape} does not match {reference.shape}.")
            if not np.isfinite(value).all():
                raise ValueError("Weights must be finite in the estimator's dtype.")
            converted.append(value.copy())
        layers = len(self.coefs)
        estimator.coefs_ = converted[:layers]
        estimator.intercepts_ = converted[layers:]
        return estimator
