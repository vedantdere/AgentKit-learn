"""Offline contract demonstration, not an LLM performance benchmark."""

import argparse

import numpy as np

from aklearn import WeightSnapshot
from aklearn.neural_network import MLPRegressor


class KnownLinearAgent:
    def propose(self, request):
        # Known coefficients demonstrate proposal acceptance without a paid API call.
        return WeightSnapshot((np.array([[2.0]]),), (np.array([1.0]),))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--training-mode", choices=("sklearn", "hybrid", "agent_only"), default="agent_only"
    )
    parser.add_argument(
        "--share-training-examples",
        action="store_true",
        help="Explicitly share sampled training inputs and targets with the agent.",
    )
    parser.add_argument("--max-training-examples", type=int, default=16)
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, 1))
    y = 2 * X[:, 0] + 1
    model = MLPRegressor(
        training_mode=args.training_mode,
        share_training_examples=args.share_training_examples,
        max_training_examples=args.max_training_examples,
        hidden_layer_sizes=(),
        solver="sgd",
        max_iter=1,
        random_state=0,
        agent=KnownLinearAgent(),
        max_trials=1,
    ).fit(X[:70], y[:70], X_val=X[70:95], y_val=y[70:95])
    print("Training mode:", model.training_mode_, "Gradient iterations:", model.n_iter_)
    print(f"Baseline validation R²: {model.baseline_score_:.4f}")
    print(f"Selected validation R²: {model.best_score_:.4f}")
    print(f"Untouched test R²: {model.score(X[95:], y[95:]):.4f}")


if __name__ == "__main__":
    main()
