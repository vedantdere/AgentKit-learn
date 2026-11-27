"""MLP replacements: change sklearn.neural_network to aklearn.neural_network."""

from functools import wraps

from sklearn.neural_network import MLPClassifier as SklearnMLPClassifier
from sklearn.neural_network import MLPRegressor as SklearnMLPRegressor
from sklearn.utils.metaestimators import available_if

from ._base import AgentRefinementMixin


class MLPClassifier(AgentRefinementMixin, SklearnMLPClassifier):
    """Sklearn MLPClassifier API with optional agent-guided refinement.

    agent=None preserves ordinary sklearn training. validation_fraction retains
    its sklearn early-stopping meaning; agent_validation_fraction is independent.
    Agent edits affect prediction weights; training loss attributes describe baseline training.
    """

    def __init__(
        self,
        hidden_layer_sizes=(100,),
        activation="relu",
        *,
        solver="adam",
        alpha=0.0001,
        batch_size="auto",
        learning_rate="constant",
        learning_rate_init=0.001,
        power_t=0.5,
        max_iter=200,
        shuffle=True,
        random_state=None,
        tol=0.0001,
        verbose=False,
        warm_start=False,
        momentum=0.9,
        nesterovs_momentum=True,
        early_stopping=False,
        validation_fraction=0.1,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-08,
        n_iter_no_change=10,
        max_fun=15000,
        agent=None,
        training_mode="auto",
        share_training_examples=False,
        max_training_examples=16,
        max_trials=3,
        agent_validation_fraction=0.2,
        scoring=None,
        task="",
        min_improvement=0.0,
        on_agent_error="raise",
    ):
        super().__init__(
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            solver=solver,
            alpha=alpha,
            batch_size=batch_size,
            learning_rate=learning_rate,
            learning_rate_init=learning_rate_init,
            power_t=power_t,
            max_iter=max_iter,
            shuffle=shuffle,
            random_state=random_state,
            tol=tol,
            verbose=verbose,
            warm_start=warm_start,
            momentum=momentum,
            nesterovs_momentum=nesterovs_momentum,
            early_stopping=early_stopping,
            validation_fraction=validation_fraction,
            beta_1=beta_1,
            beta_2=beta_2,
            epsilon=epsilon,
            n_iter_no_change=n_iter_no_change,
            max_fun=max_fun,
        )
        self.agent = agent
        self.training_mode = training_mode
        self.share_training_examples = share_training_examples
        self.max_training_examples = max_training_examples
        self.max_trials = max_trials
        self.agent_validation_fraction = agent_validation_fraction
        self.scoring = scoring
        self.task = task
        self.min_improvement = min_improvement
        self.on_agent_error = on_agent_error

    @available_if(lambda self: self.solver != "lbfgs")
    @wraps(SklearnMLPClassifier.partial_fit)
    def partial_fit(self, X, y, *args, **kwargs):
        self._check_incremental_edit()
        return super().partial_fit(X, y, *args, **kwargs)


class MLPRegressor(AgentRefinementMixin, SklearnMLPRegressor):
    """Sklearn MLPRegressor API with optional agent-guided refinement.

    agent=None preserves ordinary sklearn training. validation_fraction retains
    its sklearn early-stopping meaning; agent_validation_fraction is independent.
    Agent edits affect prediction weights; training loss attributes describe baseline training.
    """

    def __init__(
        self,
        loss="squared_error",
        hidden_layer_sizes=(100,),
        activation="relu",
        *,
        solver="adam",
        alpha=0.0001,
        batch_size="auto",
        learning_rate="constant",
        learning_rate_init=0.001,
        power_t=0.5,
        max_iter=200,
        shuffle=True,
        random_state=None,
        tol=0.0001,
        verbose=False,
        warm_start=False,
        momentum=0.9,
        nesterovs_momentum=True,
        early_stopping=False,
        validation_fraction=0.1,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-08,
        n_iter_no_change=10,
        max_fun=15000,
        agent=None,
        training_mode="auto",
        share_training_examples=False,
        max_training_examples=16,
        max_trials=3,
        agent_validation_fraction=0.2,
        scoring=None,
        task="",
        min_improvement=0.0,
        on_agent_error="raise",
    ):
        super().__init__(
            loss=loss,
            hidden_layer_sizes=hidden_layer_sizes,
            activation=activation,
            solver=solver,
            alpha=alpha,
            batch_size=batch_size,
            learning_rate=learning_rate,
            learning_rate_init=learning_rate_init,
            power_t=power_t,
            max_iter=max_iter,
            shuffle=shuffle,
            random_state=random_state,
            tol=tol,
            verbose=verbose,
            warm_start=warm_start,
            momentum=momentum,
            nesterovs_momentum=nesterovs_momentum,
            early_stopping=early_stopping,
            validation_fraction=validation_fraction,
            beta_1=beta_1,
            beta_2=beta_2,
            epsilon=epsilon,
            n_iter_no_change=n_iter_no_change,
            max_fun=max_fun,
        )
        self.agent = agent
        self.training_mode = training_mode
        self.share_training_examples = share_training_examples
        self.max_training_examples = max_training_examples
        self.max_trials = max_trials
        self.agent_validation_fraction = agent_validation_fraction
        self.scoring = scoring
        self.task = task
        self.min_improvement = min_improvement
        self.on_agent_error = on_agent_error

    @available_if(lambda self: self.solver != "lbfgs")
    @wraps(SklearnMLPRegressor.partial_fit)
    def partial_fit(self, X, y, *args, **kwargs):
        self._check_incremental_edit()
        return super().partial_fit(X, y, *args, **kwargs)
