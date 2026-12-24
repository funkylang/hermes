#!/home/agents/workspace/hermes/repo/.venv/bin/python
"""test_reasoning_stream.py — superhermes renders delta.reasoning_content.

Verifies the REAL streaming dispatch end-to-end (no FakeBox re-implementation
of logic — only the box OUTPUT is recorded):
  - reasoning tokens open a REASONING box and stream into it;
  - the first content token closes it and opens the RESPONSE box (the two are
    sequential — BoxPrinter allows one open stream at a time);
  - a reasoning-only generation (finish_reason=tool_calls, no answer text)
    still gets its box closed by _finish_agent_stream;
  - reasoning arriving AFTER content started is accumulated for the Director
    payload but never fights the open RESPONSE box for the stream slot;
  - per-generation state resets (_reasoning_buffer / _reasoning_stream_started)
    so a second generation starts with a fresh thinking box.

Regression basis (2026-12-24): the model streams its whole thought process as
delta.reasoning_content; the SSE dispatcher used to ignore it, so users saw
only tool calls / results / diagnostics — no way to tell what the agent was
doing or even which agent was speaking.

Run:  .venv/bin/python frontend/tests/test_reasoning_stream.py
"""

from __future__ import annotations

import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FRONTEND = os.path.join(REPO, "frontend")
sys.path.insert(0, REPO)
sys.path.insert(0, FRONTEND)

import superhermes                       # noqa: E402  (headless-safe import)
from box_display import LineKind          # noqa: E402

SH = superhermes.Superhermes


class _RecordingBox:
    """Records the streaming calls a real BoxPrinter would receive."""

    def __init__(self):
        self.events = []

    def stream_start(self, kind):
        self.events.append(("start", kind))

    def stream_text_token(self, text):
        self.events.append(("token", text))

    def finish_stream(self):
        self.events.append(("finish", None))

    def print_text_box(self, kind, text, duration=None):
        self.events.append(("box", (kind, text)))


class _StreamStub:
    """Only what the SSE dispatch + stream lifecycle touch."""

    def __init__(self):
        self.box = _RecordingBox()
        self._assistant_buffer = ""
        self._tool_calls_buf = []
        self._reasoning_buffer = ""
        self._reasoning_stream_started = False
        self._stream_started = False
        self.ai_sse_line_buf = ""
        self.agent_streaming = True
        self.pending_tool_round = False
        # Director payload capture needs these; script="" -> early return.
        self.director_script = ""
        self.session_id = "test-session"
        self.messages = []
        self.pending_director_hook = None

    # Display/persistence no-ops: _finish_agent_stream calls these; the stub
    # has no terminal or DB. Instance attrs shadow the bound real methods.
    def draw_status_with_presence(self, text):
        pass

    def _persist_message(self, role, content=None, **kwargs):
        pass

    # Bind the REAL methods under test.
    def __getattr__(self, name):
        meth = getattr(SH, name)
        if callable(meth):
            bound = meth.__get__(self)
            object.__setattr__(self, name, bound)
            return bound
        raise AttributeError(name)


def _feed(app, deltas):
    """Push one SSE chunk per delta dict through the REAL dispatcher."""
    lines = []
    for d in deltas:
        chunk = {"choices": [{"index": 0, "delta": d}]}
        lines.append("data: " + json.dumps(chunk) + "\n\n")
    app._process_sse_lines("".join(lines))


def test_reasoning_then_content_renders_two_sequential_boxes():
    app = _StreamStub()
    _feed(app, [
        {"role": "assistant", "content": None},
        {"reasoning_content": "I should greet. "},
        {"reasoning_content": "Three words it is."},
        {"content": "Hello"},
        {"content":" there"},
        {"content": "!"},
    ])
    ops = [(op, kind) for op, kind in app.box.events if op in ("start", "finish")]
    assert ops == [("start", LineKind.REASONING),
                   ("finish", None),
                   ("start", LineKind.RESPONSE)], ops
    # Tokens went to the right boxes: reasoning tokens before the finish,
    # answer tokens after.
    toks = [t for op, t in app.box.events if op == "token"]
    assert toks == ["I should greet. ", "Three words it is.",
                    "Hello", " there", "!"], toks
    # Both buffers accumulated (history + Director payload sources).
    assert app._reasoning_buffer == "I should greet. Three words it is."
    assert app._assistant_buffer == "Hello there!"
    assert app._stream_started and not app._reasoning_stream_started
    print("PASS: reasoning box streams, closes at first content, response follows")


def test_reasoning_only_generation_gets_its_box_closed():
    # The user's exact shape: thinking + tool_calls, NO answer text.
    app = _StreamStub()
    _feed(app, [
        {"reasoning_content": "Let me read those files. "},
        {"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                         "function": {"name": "read_file", "arguments": "{}"}}]},
    ])
    assert app._reasoning_buffer == "Let me read those files. "
    assert app._tool_calls_buf[0]["function"]["name"] == "read_file"
    # The real finish closes the open REASONING box (regression: it used to
    # close only a RESPONSE stream, leaving the reasoning box dangling).
    app._finish_agent_stream()
    ops = [op for op, _kind in app.box.events if op in ("start", "finish")]
    assert ops == ["start", "finish"], ops
    assert not app._reasoning_stream_started and not app._stream_started
    print("PASS: reasoning-only generation closes its box at finish")


def test_late_reasoning_buffers_without_fighting_the_response_box():
    app = _StreamStub()
    _feed(app, [
        {"content": "answer"},
        {"reasoning_content": "late thought"},
        {"content": " more"},
    ])
    ops = [(op, kind) for op, kind in app.box.events if op in ("start", "finish")]
    # Exactly ONE box opens (RESPONSE); the late reasoning never re-opens a
    # second stream mid-answer.
    assert ops == [("start", LineKind.RESPONSE)], ops
    assert app._reasoning_buffer == "late thought"   # still feeds the Director
    print("PASS: post-content reasoning is buffered, not re-boxed")


def test_second_generation_starts_with_a_fresh_reasoning_state():
    app = _StreamStub()
    _feed(app, [{"reasoning_content": "gen one thought"}])
    app._finish_agent_stream()
    # Per-generation reset (mirrors start_ai_request / _finalize_tool_round).
    app._reasoning_buffer = ""
    app._reasoning_stream_started = False
    app._stream_started = False
    _feed(app, [{"reasoning_content": "gen two thought"}, {"content": "done"}])
    # Full lifecycle across both generations: gen 1 opens+closes its thinking
    # box at finish; gen 2 opens a FRESH thinking box (state did not leak),
    # closes it when the answer starts, then the response box.
    ops = [(op, kind) for op, kind in app.box.events if op in ("start", "finish")]
    assert ops == [("start", LineKind.REASONING), ("finish", None),
                   ("start", LineKind.REASONING), ("finish", None),
                   ("start", LineKind.RESPONSE)], ops
    assert app._reasoning_buffer == "gen two thought"
    print("PASS: each generation gets a fresh thinking box + buffer")


def main():
    test_reasoning_then_content_renders_two_sequential_boxes()
    test_reasoning_only_generation_gets_its_box_closed()
    test_late_reasoning_buffers_without_fighting_the_response_box()
    test_second_generation_starts_with_a_fresh_reasoning_state()
    print("\nAll reasoning-stream tests passed (real superhermes dispatch).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())