"""Explicit opt-in Claude SDK example; requires configured SDK authentication.

Running this script makes model requests and may incur charges.
"""

import argparse

import numpy as np

from aklearn import ClaudeAgent, ClaudeToolAgent
from aklearn.neural_network import MLPRegressor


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
    parser.add_argument(
        "--tool-agent", action="store_true", help="Use the scoped neural-network tools."
    )
    parser.add_argument(
        "--enable-python",
        action="store_true",
        help="Enable Docker-only mathematical Python (requires --tool-agent).",
    )
    args = parser.parse_args()
    if args.enable_python and not args.tool_agent:
        parser.error("--enable-python requires --tool-agent")
    agent = ClaudeToolAgent(enable_python=args.enable_python) if args.tool_agent else ClaudeAgent()
    rng = np.random.default_rng(42)
    X = rng.uniform(-1, 1, size=(120, 1))
    y = 2 * X[:, 0] + 1
    model = MLPRegressor(
        training_mode=args.training_mode,
        share_training_examples=args.share_training_examples,
        max_training_examples=args.max_training_examples,
        hidden_layer_sizes=(),
        solver="sgd",
        max_iter=1,
        random_state=0,
        agent=agent,
        max_trials=2,
        scoring="neg_mean_squared_error",
        task=(
            "Infer the input-to-target relationship from the supplied training examples."
            if args.share_training_examples
            else "For a single input x, predict y = 2*x + 1. Improve the existing weights."
        ),
    ).fit(X[:70], y[:70], X_val=X[70:95], y_val=y[70:95])
    print("Training mode:", model.training_mode_, "Gradient iterations:", model.n_iter_)
    print("Baseline validation score:", model.baseline_score_)
    print("Selected validation score:", model.best_score_)
    print("Untouched test R²:", model.score(X[95:], y[95:]))


if __name__ == "__main__":
    main()
