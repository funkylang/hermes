"""Regression tests for stream-box boundary rendering in handle_stream_event.

Covers the phase-transition display bug where a partial response line (no trailing
newline yet) stays in stream_buffer and then gets glued onto the first tool-argument
line by the shared-buffer concat — instead of rendering before the TOOL_CALL header.
"""
from __future__ import annotations

import threading

import pytest

from agent.conversation_loop import LineKind


@pytest.fixture
def fake_cli(monkeypatch):
    """Install a fake ACTIVE_CLI and recording stubs for the display functions."""
    import agent.conversation_loop as conv_loop

    class _FakeCLI:
        lock = threading.Lock()
        user_input = ""
        header_kind = None
        current_line_kind = None

    fake = _FakeCLI()
    monkeypatch.setattr(conv_loop, "ACTIVE_CLI", fake)

    calls = []

    def stub_header(kind, title=None, duration=None):
        calls.append(("header", kind, title))
        # Mirror production behaviour: header draw updates the kind tracking.
        if kind != LineKind.DEBUG:
            fake.current_line_kind = kind
        fake.header_kind = kind

    def stub_text_line(kind, text=""):
        # LineKind.CURRENT resolves to the current box kind in production (print_text_line).
        resolved = fake.current_line_kind if kind == LineKind.CURRENT else kind
        calls.append(("line", resolved, text))
        if resolved not in (LineKind.DEBUG, LineKind.CURRENT):
            fake.current_line_kind = resolved

    monkeypatch.setattr(conv_loop, "print_header_line", stub_header)
    monkeypatch.setattr(conv_loop, "print_text_line", stub_text_line)
    return calls


def _bare_stream_agent():
    """AIAgent instance (no __init__) with just the streaming state handle_stream_event needs."""
    from run_agent import AIAgent

    agent = object.__new__(AIAgent)
    agent.stream_buffer = ""
    agent.accumulated_text = ""
    agent.reasoning_text = ""
    return agent


class TestResponseToToolCallBoundary:
    def test_partial_response_line_flushed_before_tool_header(self, fake_cli):
        """Text without a trailing newline must render before the TOOL_CALL header,
        not leak into the tool-argument box."""
        calls = fake_cli
        agent = _bare_stream_agent()

        # RESPONSE phase: complete line first (flushed on \n), then a partial tail.
        agent.handle_stream_event(LineKind.RESPONSE, "Done with the setup\n")
        agent.handle_stream_event(LineKind.RESPONSE, "Now consolidating the rule text")  # no \n

        assert agent.stream_buffer == "Now consolidating the rule text"

        # TOOL_CALL phase starts: the partial line must be flushed first.
        agent.handle_stream_event(
            LineKind.TOOL_CALL, '{"target":"memory"', title="🧠 using memory")

        # The partial RESPONSE line rendered as a RESPONSE-kind line...
        response_lines = [t for (op, kind, t) in calls if op == "line" and kind == LineKind.RESPONSE]
        assert any("Now consolidating the rule text" in t for t in response_lines)
        # ...and it did so BEFORE the tool header was drawn.
        partial_idx = next(
            i for i, c in enumerate(calls)
            if c[0] == "line" and c[1] == LineKind.RESPONSE and "Now consolidating the rule text" in (c[2] or ""))
        header_idx = next(
            i for i, c in enumerate(calls)
            if c[0] == "header" and c[1] == LineKind.TOOL_CALL)
        assert partial_idx < header_idx
        # And the buffer is clear: tool args must not inherit response text.
        assert "consolidating" not in agent.stream_buffer

    def test_no_flush_needed_when_response_ends_on_newline(self, fake_cli):
        """Control: a newline-terminated response leaves nothing to flush."""
        calls = fake_cli
        agent = _bare_stream_agent()

        agent.handle_stream_event(LineKind.RESPONSE, "All done\n")
        assert agent.stream_buffer == ""

        agent.handle_stream_event(LineKind.TOOL_CALL, '{"a":1}', title="🧠 using memory")
        # Tool args stay clean: nothing from the response phase leaked in.
        assert agent.stream_buffer == '{"a":1}'
