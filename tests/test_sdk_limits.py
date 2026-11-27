"""Regression guard: aklearn must not set response-token, turn or spending caps."""

import asyncio
from unittest.mock import patch

import pytest
from test_agents import request

from aklearn import ClaudeAgent, ClaudeToolAgent


@pytest.mark.parametrize("agent_type", [ClaudeAgent, ClaudeToolAgent])
def test_default_sessions_have_no_aklearn_deadline_or_sdk_caps(agent_type, sdk):
    module, calls, Result = sdk

    async def query(**kwargs):
        calls.append(kwargs)
        output = {"done": True} if agent_type is ClaudeToolAgent else request().weights.to_dict()
        yield Result(output)

    module.query = query
    agent = agent_type()
    assert agent.timeout is None
    with (
        patch("aklearn.tool_agent.create_weight_tool_server", return_value={}),
        patch("asyncio.wait_for", side_effect=AssertionError("Unexpected default deadline")),
    ):
        assert agent.propose(request()).parameter_count == 2
    options = calls[0]["options"]
    for key in (
        "max_turns",
        "max_budget_usd",
        "max_tokens",
        "max_output_tokens",
        "max_thinking_tokens",
        "thinking",
        "task_budget",
        "max_buffer_size",
    ):
        assert key not in vars(options)
    assert not getattr(options, "env", {})
    assert not getattr(options, "extra_args", {})


@pytest.mark.parametrize("agent_type", [ClaudeAgent, ClaudeToolAgent])
def test_explicit_deadline_remains_opt_in(agent_type, sdk):
    module, _, Result = sdk

    async def slow(**kwargs):
        await asyncio.sleep(1)
        yield Result({"done": True})

    module.query = slow
    with (
        patch("aklearn.tool_agent.create_weight_tool_server", return_value={}),
        pytest.raises(TimeoutError),
    ):
        agent_type(timeout=0.01).propose(request())


@pytest.mark.parametrize("agent_type", [ClaudeAgent, ClaudeToolAgent])
@pytest.mark.parametrize("timeout", [0, -1, True, float("inf"), float("nan"), "120"])
def test_invalid_deadline_fails_before_model_call(agent_type, timeout, sdk):
    _, calls, _ = sdk
    with pytest.raises(ValueError, match="timeout"):
        agent_type(timeout=timeout).propose(request())
    assert calls == []


def test_real_sdk_cap_defaults_are_unset():
    module = pytest.importorskip("claude_agent_sdk")
    options = module.ClaudeAgentOptions()
    assert options.max_turns is None
    assert options.max_budget_usd is None
    assert options.max_thinking_tokens is None
    assert options.env == {}
    assert options.extra_args == {}
