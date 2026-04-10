"""Tests for ChatML export, including tool ID mapping fix."""

import json
from pathlib import Path

import pytest

from scripts.export_chatml import convert_turn_to_messages, convert_conversation


class TestToolIdMapping:
    """Tests for tool call ID mapping (Finding #14 fix)."""

    def test_duplicate_tool_names_get_unique_ids(self):
        """Two calls to the same tool should get different IDs."""
        turn = {
            "role": "assistant",
            "content": "Reading two files",
            "tool_calls": [
                {"name": "Read", "input": {"file": "a.py"}},
                {"name": "Read", "input": {"file": "b.py"}},
            ],
            "tool_results": [
                {"tool_name": "Read", "output": "contents of a"},
                {"tool_name": "Read", "output": "contents of b"},
            ],
        }

        messages = convert_turn_to_messages(turn)

        # Find the assistant message with tool_calls
        assistant_msgs = [m for m in messages if m.get("role") == "assistant" and m.get("tool_calls")]
        assert len(assistant_msgs) == 1

        tool_calls = assistant_msgs[0]["tool_calls"]
        assert len(tool_calls) == 2

        # IDs should be unique
        ids = [tc["id"] for tc in tool_calls]
        assert ids[0] != ids[1], "Duplicate tool names should get different IDs"

        # Tool results should reference the correct IDs
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        assert len(tool_msgs) == 2
        assert tool_msgs[0]["tool_call_id"] == ids[0]
        assert tool_msgs[1]["tool_call_id"] == ids[1]

    def test_single_tool_call(self):
        """Single tool call should work normally."""
        turn = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"name": "Bash", "input": {"command": "ls"}},
            ],
            "tool_results": [
                {"tool_name": "Bash", "output": "file.txt"},
            ],
        }

        messages = convert_turn_to_messages(turn)
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        assert len(tool_msgs) == 1


class TestConvertConversation:
    def test_minimum_turns(self):
        """Should return None for conversations below min_turns."""
        conv = {"turns": [{"role": "user", "content": "hi"}]}
        result = convert_conversation(conv, min_turns=2)
        assert result is None

    def test_includes_system_message(self):
        """Should include system message."""
        conv = {
            "turns": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi there"},
            ]
        }
        result = convert_conversation(conv)
        assert result is not None
        assert result["messages"][0]["role"] == "system"

    def test_preserves_quality_scores(self):
        """Should include quality scores in metadata."""
        conv = {
            "turns": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi there"},
            ],
            "quality_scores": {"overall": 0.85},
        }
        result = convert_conversation(conv)
        assert result["metadata"]["quality_scores"]["overall"] == 0.85
