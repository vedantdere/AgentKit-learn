"""Progress must preserve SDK messages and keep payloads out of console logs."""

import io
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from test_agents import request

from aklearn import ClaudeAgent, ClaudeToolAgent
from aklearn.progress import SDKRenderer, stage


def test_event_callback_receives_original_payload_without_console_dump(capsys):
    payload = SimpleNamespace(
        event={
            "type": "content_block_delta",
            "delta": {"type": "input_json_delta", "partial_json": "PRIVATE_DATA"},
        }
    )
    received = []
    SDKRenderer(callback=received.append)(payload)
    output = capsys.readouterr()
    assert received == [payload]
    assert output.err == ""
    assert "PRIVATE_DATA" not in output.err
    assert output.out == ""


def test_quiet_keeps_callback_active(capsys):
    received = []
    event = SimpleNamespace()
    SDKRenderer(verbose=False, callback=received.append)(event)
    with stage("Quiet task", enabled=False):
        pass
    assert received == [event]
    assert capsys.readouterr() == ("", "")


def test_loader_cleans_up_on_failure_and_uses_stderr():
    stream = io.StringIO()
    with patch("sys.stderr", stream), pytest.raises(ValueError), stage("Loading"):
        raise ValueError("PRIVATE_DATA")
    assert "failed/cancelled" in stream.getvalue()
    assert "PRIVATE_DATA" not in stream.getvalue()


def test_json_agent_emits_all_sdk_events_and_requests_partial_stream(sdk, capsys):
    module, calls, result = sdk
    original_query = module.query
    event = SimpleNamespace(event={"type": "message_start"})

    async def query(**kwargs):
        yield event
        async for message in original_query(**kwargs):
            yield message

    module.query = query
    received = []
    ClaudeAgent(event_callback=received.append).propose(request())
    assert received[0] is event
    assert isinstance(received[-1], result)
    assert calls[0]["options"].include_partial_messages is True
    assert "[aklearn] SDK " not in capsys.readouterr().err


def test_tool_agent_accepts_verbose_and_event_callback():
    received = []
    agent = ClaudeToolAgent(verbose=False, event_callback=received.append)
    assert agent.verbose is False
    assert agent.event_callback.__self__ is received


def event(kind, **kwargs):
    return SimpleNamespace(event={"type": kind, **kwargs})


def test_text_deltas_are_continuous_and_final_message_not_duplicated(capsys):
    renderer = SDKRenderer()
    renderer(event("message_start"))
    renderer(event("content_block_delta", index=0, delta={"type": "text_delta", "text": "Hello "}))
    renderer(event("content_block_delta", index=0, delta={"type": "text_delta", "text": "world"}))
    renderer(event("content_block_stop", index=0))
    block = type("TextBlock", (), {"text": "Hello world"})()
    renderer(type("AssistantMessage", (), {"content": [block]})())
    renderer.finish()
    output = capsys.readouterr()
    assert output.err.count("Hello world") == 1
    assert output.err.count("Assistant ›") == 1
    assert "content_block_delta" not in output.err
    assert output.out == ""


def test_fallback_multiple_turns_and_tool_arguments_hidden(capsys):
    renderer = SDKRenderer()
    block = type("TextBlock", (), {"text": "Completed text"})()
    renderer(type("AssistantMessage", (), {"content": [block]})())
    renderer(
        event("content_block_start", content_block={"type": "tool_use", "name": "edit_neuron"})
    )
    renderer(
        event("content_block_delta", delta={"type": "input_json_delta", "partial_json": "SECRET"})
    )
    renderer(event("content_block_delta", delta={"type": "thinking_delta", "thinking": "PRIVATE"}))
    renderer(event("message_start"))
    renderer(event("content_block_delta", delta={"type": "text_delta", "text": "Next turn"}))
    renderer.finish()
    text = capsys.readouterr().err
    assert "Completed text" in text and "Next turn" in text
    assert "Calling tool: edit_neuron" in text
    assert "SECRET" not in text and "PRIVATE" not in text


def test_stream_sanitizes_controls_and_releases_spinner_on_finish(capsys):
    from aklearn import progress

    renderer = SDKRenderer()
    renderer.text("Safe\x1b[2J\r\x00text")
    assert renderer.marker in progress._STREAMING
    renderer.finish()
    assert renderer.marker not in progress._STREAMING
    text = capsys.readouterr().err
    assert "Safetext" in text
    assert "\x1b" not in text and "\r" not in text
