import json
from dataclasses import replace
from unittest.mock import MagicMock, patch
from urllib.error import HTTPError

import numpy as np
import pytest

from aklearn import ChatCompletionAgent, WeightRequest, WeightSnapshot


def request():
    return WeightRequest(
        WeightSnapshot((np.array([[2.0]]),), (np.array([1.0]),)),
        "A linear task",
        {"layers": [1, 1]},
        1,
        (),
    )


def test_http_json_contract(monkeypatch):
    monkeypatch.setenv("AGENTKIT_API_KEY", "test-only")
    response = MagicMock()
    response.read.return_value = json.dumps(
        {"choices": [{"message": {"content": json.dumps(request().weights.to_dict())}}]}
    ).encode()
    opener = MagicMock()
    opener.open.return_value.__enter__.return_value = response
    with patch("urllib.request.build_opener", return_value=opener):
        result = ChatCompletionAgent(model="test", base_url="http://localhost:4000/v1").propose(
            request()
        )
    assert result.parameter_count == 2
    http_request = opener.open.call_args.args[0]
    assert http_request.full_url == "http://localhost:4000/v1/chat/completions"
    payload = json.loads(http_request.data)
    assert payload["model"] == "test"
    assert "weights" in json.loads(payload["messages"][1]["content"])
    assert http_request.get_header("Authorization") == "Bearer test-only"


@pytest.mark.parametrize(
    "url", ["http://example.com", "https://user:pass@example.com", "file:///tmp/test"]
)
def test_unsafe_endpoints(url):
    with pytest.raises(ValueError):
        ChatCompletionAgent(model="test", base_url=url).propose(request())


def test_budget_and_key(monkeypatch):
    monkeypatch.delenv("AGENTKIT_API_KEY", raising=False)
    with pytest.raises(ValueError, match="budget"):
        ChatCompletionAgent(
            model="test", base_url="https://example.com/v1", max_parameters=1
        ).propose(request())
    with pytest.raises(ValueError, match="AGENTKIT_API_KEY"):
        ChatCompletionAgent(model="test", base_url="https://example.com/v1").propose(request())


def test_redirect_not_followed_and_error_redacted(monkeypatch):
    monkeypatch.setenv("AGENTKIT_API_KEY", "test-only")
    opener = MagicMock()
    opener.open.side_effect = HTTPError("https://example.com", 302, "secret", {}, None)
    with (
        patch("urllib.request.build_opener", return_value=opener) as factory,
        pytest.raises(RuntimeError, match="HTTP 302"),
    ):
        ChatCompletionAgent(model="test", base_url="https://example.com/v1").propose(request())
    handler = factory.call_args.args[0]
    assert handler.redirect_request(None, None, 302, "", {}, "https://other.example") is None


def test_http_sends_opt_in_training_examples(monkeypatch):
    monkeypatch.setenv("AGENTKIT_API_KEY", "test-only")
    examples = {"X": [[1.0]], "y": [3.0]}
    req = replace(request(), training_examples=examples)
    response = MagicMock()
    response.read.return_value = json.dumps(
        {"choices": [{"message": {"content": json.dumps(req.weights.to_dict())}}]}
    ).encode()
    opener = MagicMock()
    opener.open.return_value.__enter__.return_value = response
    with patch("urllib.request.build_opener", return_value=opener):
        ChatCompletionAgent(model="test", base_url="http://localhost:4000/v1").propose(req)
    payload = json.loads(opener.open.call_args.args[0].data)
    assert json.loads(payload["messages"][1]["content"])["training_examples"] == examples
