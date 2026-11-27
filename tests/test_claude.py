import asyncio
import json
from dataclasses import replace

import pytest
from test_agents import request

from aklearn import ClaudeAgent


def test_sdk_contract_and_tool_isolation(sdk):
    _, calls, _ = sdk
    result = ClaudeAgent(model="test").propose(request())
    assert result.parameter_count == 2
    options = calls[0]["options"]
    assert options.model == "test"
    assert options.tools == []
    assert options.setting_sources == []
    assert options.strict_mcp_config is True
    assert options.mcp_servers == {}
    assert options.output_format["type"] == "json_schema"
    prompt = json.loads(calls[0]["prompt"])
    assert set(prompt) == {"task", "architecture", "weights", "trial", "history"}
    assert prompt["weights"] == request().weights.to_dict()


def test_notebook_running_loop_and_async(sdk):
    async def run():
        agent = ClaudeAgent()
        assert agent.propose(request()).parameter_count == 2
        assert (await agent.apropose(request())).parameter_count == 2

    asyncio.run(run())


def test_failed_sdk_result(sdk):
    module, _, Result = sdk

    async def query(**kwargs):
        yield Result(None, is_error=True)

    module.query = query
    with pytest.raises(RuntimeError, match="could not produce"):
        ClaudeAgent().propose(request())


def test_missing_output_and_timeout(sdk):
    module, _, Result = sdk

    async def query(**kwargs):
        yield Result(None)

    module.query = query
    with pytest.raises(ValueError, match="no structured"):
        ClaudeAgent().propose(request())

    async def slow(**kwargs):
        await asyncio.sleep(1)
        yield Result(None)

    module.query = slow
    with pytest.raises(TimeoutError):
        ClaudeAgent(timeout=0.01).propose(request())


def test_budget_prevents_sdk_calls(sdk):
    _, calls, _ = sdk
    with pytest.raises(ValueError, match="budget"):
        ClaudeAgent(max_parameters=1).propose(request())
    assert calls == []


def test_installed_sdk_accepts_options():
    sdk = pytest.importorskip("claude_agent_sdk")
    # Constructs real SDK options without starting a CLI or a model request.
    options = sdk.ClaudeAgentOptions(
        tools=[],
        setting_sources=[],
        strict_mcp_config=True,
        output_format={"type": "json_schema", "schema": {"type": "object"}},
    )
    assert options.tools == []


def test_sdk_sends_opt_in_training_examples(sdk):
    _, calls, _ = sdk
    examples = {"X": [[1.0], [2.0]], "y": [3.0, 5.0]}
    req = replace(request(), training_examples=examples)
    ClaudeAgent().propose(req)
    assert json.loads(calls[0]["prompt"])["training_examples"] == examples
    assert "true targets y" in calls[0]["options"].system_prompt
