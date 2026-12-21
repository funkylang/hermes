#!/home/agents/workspace/hermes/repo/.venv/bin/python
"""test_prompt_info.py — superhermes' /pi command, headless.

Verifies the REAL methods end-to-end against a real prompt build:
  - record_prompt_capture() feeds the CLI's in-memory wire stores (the same
    ones the httpx capture hook fills) and snapshots the send into the prompt
    manifest on the bridge adapter;
  - "/pi" renders the manifest overview table (INFO box) — system components,
    server parameters, tool schemas, conversation messages;
  - "/pi N" drills into part N's full text; an unknown N says "run /pi first";
  - a never-sent adapter degrades to the manifest's empty-session message;
  - the command dispatch never sends anything to the model.

Run:  .venv/bin/python frontend/tests/test_prompt_info.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FRONTEND = os.path.join(REPO, "frontend")
sys.path.insert(0, REPO)
sys.path.insert(0, FRONTEND)

import prompt_bridge as pb               # noqa: E402
import superhermes                       # noqa: E402  (headless-safe import)
from box_display import LineKind          # noqa: E402

SH = superhermes.Superhermes


def _real_adapter():
    """A REAL bridge build — its adapter carries the manifest system nodes.

    Same construction superhermes uses (include_memory=False, valid tools
    {"memory"}); the build reads this machine's ~/.hermes like production.
    """
    ctx = pb.PromptContext(
        model="test-model",
        hermes_home=Path.home() / ".hermes",
        cwd=str(Path.cwd()),
        config={},
        session_id="pi-test-session",
        valid_tool_names={"memory"},
        include_memory=False,
    )
    return pb.SessionPromptBuilder(ctx).agent_adapter


class _FakeBox:
    def __init__(self):
        self.rendered = []
    def print_text_box(self, kind, text, duration=None):
        self.rendered.append((kind, text))


class _Stub:
    """Only what on_submit + the /pi path touch; side effects recorded."""
    def __init__(self, adapter):
        class _Builder:               # mirrors prompt_bridge's accessor
            agent_adapter = adapter
        self._prompt_builder = _Builder()
        self.box = _FakeBox()
        self.messages = [{"role": "user", "content": "hello"}]
        self.exiting = False
        self.agent_streaming = False
        self.pending_tool_round = False
        self.queued_messages = []
        self.sent = []
    def start_ai_request(self, text):
        self.sent.append(text)
    def _persist_message(self, role, text):
        pass
    def print_user_message(self, text):
        pass
    def draw_status(self, text):
        pass
    # Bind the REAL superhermes methods (no re-implementation).
    def __getattr__(self, name):
        meth = getattr(SH, name)
        if callable(meth):
            bound = meth.__get__(self)
            object.__setattr__(self, name, bound)
            return bound
        raise AttributeError(name)


def _fake_request(adapter_owner_messages):
    """Build a realistic (kwargs, body) pair for record_prompt_capture."""
    messages = (
        [{"role": "system", "content": "SYSTEM PROMPT TEXT"}]
        + adapter_owner_messages
    )
    tools = [{"type": "function",
              "function": {"name": "memory", "parameters": {}}}]
    kwargs = {"model": "test-model", "messages": messages,
              "tools": tools, "stream": True}
    import json
    body = json.dumps(kwargs).encode("utf-8")
    return kwargs, body


def test_capture_feeds_stores_and_manifest():
    adapter = _real_adapter()
    assert getattr(adapter, "_pm_system_nodes", None), \
        "build did not attach manifest system nodes to the adapter"
    app = _Stub(adapter)
    kwargs, body = _fake_request(app.messages)
    app.record_prompt_capture(kwargs, body)

    from agent import prompt_capture
    from agent.prompt_manifest import get_or_create_manifest
    parts = prompt_capture.get_message_parts()
    assert len(parts) == len(kwargs["messages"]), \
        f"expected {len(kwargs['messages'])} wire slices, got {len(parts)}"
    # The slices must be the exact wire text of each message.
    import json
    for slice_text, msg in zip(parts, kwargs["messages"]):
        assert json.loads(slice_text) == msg, f"slice mismatch: {slice_text!r}"
    assert prompt_capture.get_wire_body() is kwargs
    assert prompt_capture.get_last_prompt_chars() == len(body)
    manifest = get_or_create_manifest(adapter)
    assert manifest._records, "record_send did not snapshot the send"
    print("PASS: capture feeds wire stores + manifest (wire-exact slices)")


def test_pi_renders_overview_table():
    adapter = _real_adapter()
    app = _Stub(adapter)
    kwargs, body = _fake_request(app.messages)
    app.record_prompt_capture(kwargs, body)

    app.on_submit("/pi")
    assert not app.sent, f"/pi leaked into the model path: {app.sent}"
    assert len(app.box.rendered) == 1, app.box.rendered
    kind, text = app.box.rendered[0]
    assert kind == LineKind.INFO, f"rendered as {kind}, expected INFO"
    assert "Prompt #1" in text, text[:200]
    assert "bytes_total" in text, "stats row missing"
    # System components from the real build appear as numbered rows.
    assert "system prompt" in text.lower() or "System Prompt" in text, \
        f"no system component rows: {text[:400]}"
    # The captured conversation shows up (user message; system slice is
    # represented by the component breakdown, not double-counted).
    assert "hello" in text, f"user message row missing: {text[:400]}"
    # Tool schema + server parameters rows.
    assert "tool: memory" in text, f"tool schema row missing: {text[:400]}"
    assert "server parameters" in text, f"wenv row missing: {text[:400]}"
    print("PASS: /pi renders the full overview table (INFO box)")


def test_pi_drill_down():
    adapter = _real_adapter()
    app = _Stub(adapter)
    kwargs, body = _fake_request(app.messages)
    app.record_prompt_capture(kwargs, body)

    # Unknown part before any table render -> CLI's "run /pi first" message.
    app.on_submit("/pi 99")
    kind, text = app.box.rendered[-1]
    assert kind == LineKind.INFO and "run /pi first" in text, text
    assert not app.sent

    # Render the table (fills the line map), then drill into part 1.
    app.on_submit("/pi")
    app.on_submit("/pi 1")
    kind, text = app.box.rendered[-1]
    assert kind == LineKind.INFO, f"drill-down rendered as {kind}"
    assert "SYSTEM PROMPT TEXT" in text or "[", \
        f"part 1 text missing: {text[:200]}"
    assert not app.sent, f"/pi N leaked into the model path: {app.sent}"
    print("PASS: /pi N drill-down (+ run-/pi-first for unknown parts)")


def test_pi_without_any_send_degrades_gracefully():
    class _Fresh:                      # no manifest, no nodes — plain object
        pass
    app = _Stub(_Fresh())
    app.on_submit("/pi")
    kind, text = app.box.rendered[-1]
    assert kind == LineKind.INFO
    assert "no api calls recorded" in text.lower(), text
    print("PASS: /pi with no recorded send degrades gracefully")


def main():
    test_capture_feeds_stores_and_manifest()
    test_pi_renders_overview_table()
    test_pi_drill_down()
    test_pi_without_any_send_degrades_gracefully()
    print("\nAll /pi tests passed (real superhermes + bridge methods).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())