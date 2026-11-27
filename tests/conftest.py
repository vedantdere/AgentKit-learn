import sys
from types import SimpleNamespace

import pytest
from test_agents import request


@pytest.fixture
def sdk(monkeypatch):
    calls = []

    class Options:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class Result:
        def __init__(self, output, is_error=False, subtype="success"):
            self.structured_output = output
            self.is_error = is_error
            self.subtype = subtype

    async def query(**kwargs):
        calls.append(kwargs)
        yield Result(request().weights.to_dict())

    module = SimpleNamespace(ClaudeAgentOptions=Options, ResultMessage=Result, query=query)
    monkeypatch.setitem(sys.modules, "claude_agent_sdk", module)
    return module, calls, Result
