"""aklearn (agentKit Learn): experimental agent-guided MLP weight editing by Wave Code."""

from .agents import ChatCompletionAgent, TrialResult, WeightAgent, WeightRequest
from .claude import ClaudeAgent
from .estimators import AgentMLPClassifier, AgentMLPRegressor
from .neural_network import MLPClassifier, MLPRegressor
from .tool_agent import ClaudeToolAgent
from .tools import WeightToolSession
from .weights import WeightSnapshot

__version__ = "0.1.0"
__all__ = [
    "AgentMLPClassifier",
    "AgentMLPRegressor",
    "ChatCompletionAgent",
    "ClaudeAgent",
    "ClaudeToolAgent",
    "MLPClassifier",
    "MLPRegressor",
    "TrialResult",
    "WeightAgent",
    "WeightRequest",
    "WeightSnapshot",
    "WeightToolSession",
]
