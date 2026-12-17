"""Tests for the fork's patches: OpenCode + DeepSeek, entry-point integrations, operator tools."""
from types import SimpleNamespace

import pytest

from uni_robot_agent.agents.opencode.config import OPENCODE_PROFILES, OpenCodeConfig
from uni_robot_agent.integrations import load_integration
from uni_robot_agent.provider.backends.deepseek.chat_completions import DeepSeekChatCompletionsAdapter
from uni_robot_agent.tools.operator import END_COMMAND, OperatorChannel, OperatorTools


def opencode_args(profile):
    return SimpleNamespace(interaction_mode="tool_calling", opencode_version="1.19.5",
                           provider_url="https://api.example/v1", provider_profile=profile,
                           context_policy="identity", reasoning_effort="none")


def test_opencode_accepts_deepseek_profile():
    assert "deepseek.chat_completions" in OPENCODE_PROFILES
    OpenCodeConfig.validate_config(opencode_args("deepseek.chat_completions"), explicit=set())


def test_opencode_rejects_unknown_profile():
    with pytest.raises(ValueError):
        OpenCodeConfig.validate_config(opencode_args("passthrough.responses"), explicit=set())


def test_deepseek_thinking_can_be_disabled():
    request = {"model": "m", "input": "hi", "reasoning": {"effort": "high"}, "stream": False}
    body = DeepSeekChatCompletionsAdapter(thinking=False).encode_request(request).body
    assert body["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in body


def test_unknown_integration_is_reported():
    with pytest.raises(ValueError, match="not available"):
        load_integration("no_such_integration_xyz")


def test_operator_loop_round_trip():
    replies = []
    channel = OperatorChannel(on_reply=replies.append)
    tools = {tool.name: tool for tool in OperatorTools(channel).get_tools()}
    channel.submit("left arm up 2 cm")
    result = tools["wait_for_command"].handler(timeout_s=10)
    assert result.extra == {"command": "left arm up 2 cm", "end": False}
    tools["reply"].handler(text="done")
    assert replies == ["done"]
    channel.submit(END_COMMAND)
    assert tools["wait_for_command"].handler(timeout_s=10).extra["end"] is True


def test_operator_wait_times_out():
    channel = OperatorChannel(on_reply=lambda text: None)
    assert channel.next(0.01) is None
