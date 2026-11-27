"""Deterministic offline tool demonstration, not an LLM performance benchmark."""

import numpy as np

from aklearn import WeightToolSession
from aklearn.neural_network import MLPRegressor


class LocalToolAgent:
    def propose(self, request):
        session = WeightToolSession(request)
        print("Initial prediction:", session.call("run_forward", X=[[0.0], [1.0]]))
        session.call("edit_neuron", layer=0, neuron=0, incoming=[2.0], bias=1.0)
        print("Parameter changes:", session.call("compare_checkpoints"))
        print("Programmed prediction:", session.call("run_forward", X=[[0.0], [1.0]]))
        return session.snapshot()


def main():
    X = np.linspace(-1, 1, 40).reshape(-1, 1)
    y = 2 * X[:, 0] + 1
    model = MLPRegressor(
        hidden_layer_sizes=(),
        training_mode="agent_only",
        agent=LocalToolAgent(),
        random_state=0,
        max_trials=1,
    ).fit(X[:25], y[:25], X_val=X[25:], y_val=y[25:])
    print("Validation score:", model.best_score_)
    print("Gradient iterations:", model.n_iter_)


if __name__ == "__main__":
    main()
