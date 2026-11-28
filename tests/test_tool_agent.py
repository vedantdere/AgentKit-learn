import asyncio
import json
from unittest.mock import patch

import numpy as np
import pytest
from test_tools import request

from aklearn import ClaudeToolAgent, WeightToolSession
from aklearn.neural_network import MLPRegressor
from aklearn.tool_agent import create_weight_tool_server
from aklearn.tools import TOOL_SCHEMAS


def test_tool_agent_uses_private_candidate_and_no_weight_dump(sdk, tmp_path):
    module, calls, Result = sdk
    original = request()

    async def query(**kwargs):
        calls.append(kwargs)
        messages = [m async for m in kwargs["prompt"]]
        payload = json.loads(messages[0]["message"]["content"])
        assert "weights" not in payload
        session = kwargs["options"].mcp_servers["aklearn"]
        session.call("edit_neuron", layer=0, neuron=0, bias=3)
        session.call("export_model")
        yield Result({"done": True})

    module.query = query
    with patch(
        "aklearn.tool_agent.create_weight_tool_server",
        side_effect=lambda session, **kwargs: session,
    ):
        agent = ClaudeToolAgent()
        weights = agent.propose(original)
    assert weights.intercepts[0][0] == 3
    assert original.weights.intercepts[0][0] == 0
    options = calls[0]["options"]
    assert options.tools == []
    assert options.setting_sources == []
    assert options.strict_mcp_config is True
    assert set(options.allowed_tools) == {f"mcp__aklearn__{name}" for name in TOOL_SCHEMAS}
    path = agent.save_export("candidate-1.npz", tmp_path / "candidate.npz")
    assert path.is_file()
    with pytest.raises(FileExistsError):
        agent.save_export("candidate-1.npz", path)
    assert agent.last_tool_history_ == [
        {"tool": "edit_neuron", "success": True},
        {"tool": "export_model", "success": True},
    ]


def test_tool_proposal_is_still_validation_gated(sdk):
    module, _, Result = sdk

    async def query(**kwargs):
        session = kwargs["options"].mcp_servers["aklearn"]
        session.call("write_weights", layer=0, values=[[2.0]])
        session.call("write_weights", layer=0, tensor="intercepts", values=[1.0])
        yield Result({"done": True})

    module.query = query
    X = np.linspace(-1, 1, 40).reshape(-1, 1)
    y = 2 * X[:, 0] + 1
    with patch(
        "aklearn.tool_agent.create_weight_tool_server",
        side_effect=lambda session, **kwargs: session,
    ):
        model = MLPRegressor(
            hidden_layer_sizes=(),
            agent=ClaudeToolAgent(),
            training_mode="agent_only",
            max_trials=1,
            random_state=0,
        ).fit(X[:25], y[:25], X_val=X[25:], y_val=y[25:])
    assert model.best_score_ == pytest.approx(1)
    assert model.n_iter_ == 0
    np.testing.assert_allclose(model.predict(X), y)

    async def bad(**kwargs):
        session = kwargs["options"].mcp_servers["aklearn"]
        session.call("write_weights", layer=0, values=[[0.0]])
        session.call("write_weights", layer=0, tensor="intercepts", values=[999.0])
        yield Result({"done": True})

    module.query = bad
    with patch(
        "aklearn.tool_agent.create_weight_tool_server",
        side_effect=lambda session, **kwargs: session,
    ):
        rejected = MLPRegressor(
            hidden_layer_sizes=(),
            agent=ClaudeToolAgent(),
            training_mode="agent_only",
            max_trials=1,
            random_state=0,
        ).fit(X[:25], y[:25], X_val=X[25:], y_val=y[25:])
    assert rejected.best_score_ == rejected.baseline_score_
    assert not rejected.history_[1].accepted


def test_tool_agent_failure_and_budget(sdk):
    module, _, Result = sdk

    async def query(**kwargs):
        yield Result(None, is_error=True)

    module.query = query
    with (
        patch("aklearn.tool_agent.create_weight_tool_server", return_value={}),
        pytest.raises(RuntimeError),
    ):
        ClaudeToolAgent().propose(request())
    with pytest.raises(ValueError, match="budget"):
        ClaudeToolAgent(max_parameters=1).propose(request())


def test_real_sdk_tool_registration_and_handlers():
    sdk = pytest.importorskip("claude_agent_sdk")
    session = WeightToolSession(request())
    registered = []
    original_tool = sdk.tool

    def record(*args, **kwargs):
        decorator = original_tool(*args, **kwargs)

        def wrap(handler):
            tool = decorator(handler)
            registered.append(tool)
            return tool

        return wrap

    tool_records = []
    with patch.object(sdk, "tool", side_effect=record):
        server = create_weight_tool_server(
            session, tool_callback=lambda record, weights: tool_records.append((record, weights))
        )
    assert server["type"] == "sdk"
    assert {tool.name for tool in registered} == set(TOOL_SCHEMAS)

    async def run():
        for tool in registered:
            if tool.name == "get_architecture":
                result = await tool.handler({})
                assert json.loads(result["content"][0]["text"])["parameter_count"] == 9
            if tool.name == "write_weights":
                result = await tool.handler({"layer": 0, "values": [[1]]})
                assert result["is_error"] is True

    asyncio.run(run())
    assert {record["tool"] for record, weights in tool_records} == {
        "get_architecture",
        "write_weights",
    }
    assert {record["success"] for record, weights in tool_records} == {True, False}
    assert all(weights.parameter_count == 9 for record, weights in tool_records)
